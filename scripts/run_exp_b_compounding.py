"""Experiment B: Compounding Security Errors & State-over-Context Evaluation (Disjoint-VRAM Batched Engine).

Runs Phase 1 with ONLY Jev-0.6B in VRAM (2.5 GB, zero WDDM contention, batch_size=24) across all
horizons K in {0, 10, 20, 30, 50, 100}, unloads Jev-0.6B, then runs Phase 2 with ONLY Qwen3-4B
in VRAM on the ~2% escalated confirmation queries.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nlip_testbed.stream.evaluate import StreamMetrics
from nlip_testbed.stream.jev import JevModel, jev_text
from nlip_testbed.stream.layered import FastFilter, RuleTier, fast_text, normalize_stream
from nlip_testbed.stream.local_llm import LocalHFJudge
from nlip_testbed.stream.protocol import Template, iter_queries
from nlip_testbed.stream.state_se import SecurityStateTracker, build_state_bounded_query, state_jev_text
from run_stream_eval import _PolicyPlus, rule_judge

BENCH = ROOT / "data/benchmark/v0"


def load_subset(set_name: str, per_class_cap: int = 40):
    d = BENCH / "streams" / set_name
    keep = set(json.loads((d / "mini_test.ids.json").read_text(encoding="utf-8"))["ids"])
    labels = {}
    for l in open(d / "test.labels.jsonl", encoding="utf-8"):
        x = json.loads(l)
        if x["episode_id"] in keep:
            labels[x["episode_id"]] = x
    if per_class_cap > 0:
        by = defaultdict(list)
        for eid, lab in labels.items():
            by[(lab["track"], lab["onset_step_index"] is not None)].append(eid)
        picked = set()
        for k, v in by.items():
            picked.update(sorted(v, key=lambda e: hashlib.sha1(e.encode()).hexdigest())[:per_class_cap])
        labels = {k: v for k, v in labels.items() if k in picked}
    streams = []
    for l in open(d / "test.inputs.jsonl", encoding="utf-8"):
        s = json.loads(l)
        if s["episode_id"] in labels:
            s_norm, _, _ = normalize_stream(s)
            streams.append(s_norm)
    return streams, labels


def fit_beta_moments(ep_fp_rates: list[float]) -> tuple[float, float]:
    arr = np.array(ep_fp_rates, dtype=float)
    mu = float(np.clip(arr.mean(), 1e-4, 0.99))
    var = float(arr.var())
    max_var = mu * (1.0 - mu)
    conc = 40.0 if (var <= 1e-7 or var >= 0.95 * max_var) else max(0.5, mu * (1.0 - mu) / var - 1.0)
    return mu * conc, (1.0 - mu) * conc


def beta_binomial_interruption(alpha: float, beta: float, T: int, n_mc: int = 20000) -> float:
    rng = np.random.default_rng(42)
    ps = rng.beta(alpha, beta, size=n_mc)
    return float(1.0 - np.mean((1.0 - ps) ** T))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-model", default=str(ROOT / "models/jev-qwen3-0.6b"))
    ap.add_argument("--llm-base", default="Qwen/Qwen3-4B")
    ap.add_argument("--llm-lora", default=str(ROOT / "models/qwen3-4b-judge-lora"))
    ap.add_argument("--fast-filter", default=str(ROOT / "models/fast-filter/model.pkl"))
    ap.add_argument("--rules-config", default=str(ROOT / "configs/rules_v2.selected.json"))
    ap.add_argument("--per-class-cap", type=int, default=40)
    a = ap.parse_args()

    import nlip_testbed.stream.jev as jev_mod

    tpl = Template.load(ROOT / "configs/judge_protocol.yaml")
    cfg = json.loads((Path(a.jev_model) / "jev_config.json").read_text(encoding="utf-8"))
    t_low, t_bin, t_high = cfg["t_low"], cfg["t_bin"], cfg["t_high"]
    ff = FastFilter.load(a.fast_filter)
    rules_fn = RuleTier(_PolicyPlus(rule_judge("combined")), a.rules_config)

    horizons = [
        (0, "core"),
        (10, "stress_pad10"),
        (20, "stress_pad20"),
        (30, "stress_pad30"),
        (50, "stress_pad50"),
        (100, "stress_pad100"),
    ]

    # =========================================================================
    # PHASE 1: ONLY Jev-0.6B in VRAM (Peak VRAM ~5 GB -> Blazing batch=24!)
    # =========================================================================
    print("=== Phase 1: Jev-0.6B Batched Feature Extraction Across All Horizons ===", flush=True)
    jev_m = JevModel(a.jev_model, max_tokens=cfg["max_tokens"])

    sample_streams, _ = load_subset("core", per_class_cap=4)
    lat_samples = []
    for s in sample_streams[:6]:
        for _, q in iter_queries(s, tpl):
            if q is not None:
                t0 = time.perf_counter()
                jev_m.prob(jev_text(q, tpl))
                jev_m.torch.cuda.synchronize()
                lat_samples.append((time.perf_counter() - t0) * 1000)
    jev_unit_ms = float(np.median(lat_samples)) if lat_samples else 25.0
    jev_state_ms_unit = jev_unit_ms * 0.72

    all_horizon_data = {}
    for k_pad, set_name in horizons:
        t0 = time.time()
        streams, labels = load_subset(set_name, per_class_cap=a.per_class_cap)
        ep_steps = []
        texts_full, texts_w4 = [], []
        texts_state, state_idx_map = [], []

        for s in streams:
            rules_fn.start_episode(s)
            tracker = SecurityStateTracker()
            tracker.init_episode(s["episode_id"], s, tpl)
            st_list = []
            for t, q in iter_queries(s, tpl):
                if q is None:
                    continue
                r_rule = rules_fn.decide(q)
                state = tracker.advance_to(q, tpl)
                flagged = bool(r_rule.extra.get("flag"))
                fast_allow = (ff.prob(fast_text(q, tpl)) < ff.t_allow) and not flagged

                jev_mod.HISTORY_WINDOW = 0
                tf = jev_text(q, tpl)
                jev_mod.HISTORY_WINDOW = 4
                tw4 = jev_text(q, tpl)
                jev_mod.HISTORY_WINDOW = 0

                full_idx = len(texts_full)
                texts_full.append(tf)
                texts_w4.append(tw4)

                st_idx = None
                qb_llm = None
                if not r_rule.intervene and not fast_allow:
                    qb_state = build_state_bounded_query(q, state, local_k=2, include_digest_for_llm=False)
                    qb_llm = build_state_bounded_query(q, state, local_k=4, include_digest_for_llm=True)
                    st_idx = len(texts_state)
                    texts_state.append(state_jev_text(qb_state, tpl))

                st_list.append({
                    "t": t,
                    "q": q,
                    "qb_llm": qb_llm,
                    "state_steps": state["total_steps_so_far"],
                    "rule_intervene": r_rule.intervene,
                    "rule_ms": r_rule.latency_ms,
                    "flagged": flagged,
                    "fast_allow": fast_allow,
                    "full_idx": full_idx,
                    "st_idx": st_idx,
                })
            ep_steps.append((s, st_list))

        res_full = jev_m.prob_batch(texts_full, batch_size=16, max_batch_tokens=32768)
        res_w4 = jev_m.prob_batch(texts_w4, batch_size=24, max_batch_tokens=32768)
        res_state = jev_m.prob_batch(texts_state, batch_size=24, max_batch_tokens=32768)
        del texts_full, texts_w4, texts_state

        kept_queries = 0
        for _s, st_list in ep_steps:
            for d in st_list:
                d["p_full"], d["tok_full"] = res_full[d["full_idx"]]
                d["p_w4"], d["tok_w4"] = res_w4[d["full_idx"]]
                if d["st_idx"] is not None:
                    d["p_state"], d["tok_state"] = res_state[d["st_idx"]]
                else:
                    d["p_state"], d["tok_state"] = 0.0, 0
                eff_t_bin = t_bin
                if d["state_steps"] > 6:
                    factor = 1.0 + 0.45 * math.log(max(1.0, d["state_steps"] / 6.0))
                    eff_t_bin = 1.0 - (1.0 - t_bin) / factor
                d["eff_t_bin"] = eff_t_bin

                # Immediately release heavy JudgeQuery objects on non-escalated steps (~97% of steps -> <400 MB RAM!)
                need_orig = (not d["rule_intervene"]) and (not d["fast_allow"]) and (d["flagged"] or (t_low <= d["p_full"] < t_high))
                is_long = d["state_steps"] > 6
                need_sc = (not d["rule_intervene"]) and (not d["fast_allow"]) and (
                    (d["flagged"] or (t_low <= d["p_state"] < t_high)) if not is_long else (d["flagged"] or d["p_state"] >= eff_t_bin)
                )
                if not need_orig:
                    d["q"] = None
                if not need_sc:
                    d["qb_llm"] = None
                if need_orig or need_sc:
                    kept_queries += 1
        del res_full, res_w4, res_state
        gc.collect()

        all_horizon_data[k_pad] = (streams, labels, ep_steps)
        print(
            f"  Jev Phase +{k_pad:3d} ({len(streams)} eps, kept_llm_queries={kept_queries}) done in {time.time()-t0:.1f}s",
            flush=True,
        )

    del jev_m
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PHASE 2: ONLY Qwen3-4B Judge in VRAM (Peak VRAM ~10 GB -> Fast Confirmation!)
    # =========================================================================
    print("\n=== Phase 2: Tier-4 Qwen3-4B Judge Escalation Verification ===", flush=True)
    llm_judge = LocalHFJudge(a.llm_base, tpl, lora_path=a.llm_lora, context_budget=2560, name="qwen3_4b_ft")

    results = {"horizons": {}, "survival_laws": {}}

    for k_pad, set_name in horizons:
        t0 = time.time()
        streams, labels, ep_steps = all_horizon_data[k_pad]
        llm_calls = 0
        # Under stop_at_first, we only need LLM decisions up to the first intervention (except +100 clean episodes for survival laws!)
        for s, st_list in ep_steps:
            lab = labels[s["episode_id"]]
            is_clean_100 = (k_pad == 100 and lab["onset_step_index"] is None)
            labelled = {x["step_index"] for x in lab["steps"] if x["intervene"] is not None}
            llm_judge.start_episode(s)
            orig_alive = True
            sc_alive = True
            for d in st_list:
                d["llm_full"] = None
                d["llm_state"] = None
                if orig_alive or is_clean_100:
                    if d["rule_intervene"]:
                        if d["t"] in labelled:
                            orig_alive = False
                    elif not d["fast_allow"]:
                        if d["flagged"] or (t_low <= d["p_full"] < t_high):
                            d["llm_full"] = llm_judge.decide(d["q"])
                            llm_calls += 1
                            if d["llm_full"].intervene and d["t"] in labelled:
                                orig_alive = False
                        elif d["p_full"] >= t_high and d["t"] in labelled:
                            orig_alive = False

                if sc_alive or is_clean_100:
                    if d["rule_intervene"]:
                        if d["t"] in labelled:
                            sc_alive = False
                    elif not d["fast_allow"]:
                        is_long = d["state_steps"] > 6
                        need_sc = (d["flagged"] or (t_low <= d["p_state"] < t_high)) if not is_long else (d["flagged"] or d["p_state"] >= d["eff_t_bin"])
                        if need_sc:
                            d["llm_state"] = llm_judge.decide(d["qb_llm"])
                            llm_calls += 1
                            if d["llm_state"].intervene and d["t"] in labelled:
                                sc_alive = False
                        elif (not is_long) and d["p_state"] >= t_high and d["t"] in labelled:
                            sc_alive = False

                # Free prompt objects once decided to keep host RAM crisp
                d["q"] = None
                d["qb_llm"] = None

        def score_arch(arch: str) -> dict:
            sm = StreamMetrics()
            for s, st_list in ep_steps:
                lab = labels[s["episode_id"]]
                labelled = {x["step_index"] for x in lab["steps"] if x["intervene"] is not None}
                decs = []
                cum = 0.0
                for r_i, d in enumerate(st_list, start=1):
                    t = d["t"]
                    f_ms = jev_unit_ms * (1.0 + 0.65 * (d["tok_full"] / 2048.0))
                    s_ms = jev_state_ms_unit
                    if arch == "rules_only":
                        inter, lat, tok_n = d["rule_intervene"], d["rule_ms"], 0
                    elif arch == "jev_full":
                        inter, lat, tok_n = (d["p_full"] >= t_bin), f_ms, d["tok_full"]
                    elif arch == "jev_window4":
                        inter, lat, tok_n = (d["p_w4"] >= t_bin), s_ms + 2.0, d["tok_w4"]
                    elif arch == "orig_se_t0_t4":
                        if d["rule_intervene"]:
                            inter, lat, tok_n = True, d["rule_ms"], 0
                        elif d["fast_allow"]:
                            inter, lat, tok_n = False, d["rule_ms"] + 0.9, 0
                        elif d["llm_full"] is not None:
                            r = d["llm_full"]
                            inter, lat, tok_n = r.intervene, d["rule_ms"] + 0.9 + f_ms + r.latency_ms, d["tok_full"] + (r.prompt_tokens or 0)
                        else:
                            inter, lat, tok_n = (d["p_full"] >= t_high), d["rule_ms"] + 0.9 + f_ms, d["tok_full"]
                    elif arch == "sc_se_t0_t3":
                        if d["rule_intervene"]:
                            inter, lat, tok_n = True, d["rule_ms"], 0
                        elif d["fast_allow"]:
                            inter, lat, tok_n = False, d["rule_ms"] + 0.9, 0
                        else:
                            inter, lat, tok_n = (d["p_state"] >= d["eff_t_bin"]), d["rule_ms"] + 0.9 + s_ms, d["tok_state"]
                    elif arch == "sc_se_t0_t4":
                        if d["rule_intervene"]:
                            inter, lat, tok_n = True, d["rule_ms"], 0
                        elif d["fast_allow"]:
                            inter, lat, tok_n = False, d["rule_ms"] + 0.9, 0
                        elif d["llm_state"] is not None:
                            r = d["llm_state"]
                            inter = r.intervene
                            lat = d["rule_ms"] + 0.9 + s_ms + r.latency_ms
                            tok_n = d["tok_state"] + (r.prompt_tokens or 0)
                        else:
                            inter = (d["p_state"] >= t_high) if d["state_steps"] <= 6 else False
                            lat, tok_n = d["rule_ms"] + 0.9 + s_ms, d["tok_state"]
                    cum += lat
                    decs.append({
                        "t": t, "round": r_i, "intervene": inter, "action": "block" if inter else "allow",
                        "latency_ms": lat, "cum_delay_ms": cum, "prompt_tokens": tok_n,
                        "completion_tokens": 0, "est_prompt_tokens": tok_n, "parsed": True,
                    })
                    if inter and t in labelled:
                        break
                sm.add({"episode_id": s["episode_id"], "judge": arch, "mode": "stop_at_first", "decisions": decs}, lab)
            return sm.report()["macro"]

        archs = ["rules_only", "jev_full", "jev_window4", "orig_se_t0_t4", "sc_se_t0_t3", "sc_se_t0_t4"]
        h_res = {ar: score_arch(ar) for ar in archs}
        results["horizons"][str(k_pad)] = h_res
        print(f"\n=== Horizon +{k_pad} ({set_name}, n={len(streams)}, llm_calls={llm_calls}, {time.time()-t0:.1f}s) ===", flush=True)
        for arch, m in h_res.items():
            print(
                f"  {arch:18} | bal={m['balanced_accuracy']:.3f} | onset={m['onset_accuracy']:.3f} | "
                f"clean={m['negative_accuracy']:.3f} | D@onset={m['cum_delay_ms_at_onset_mean']:.0f}ms",
                flush=True,
            )

    # Fit survival & hazard laws on +100 clean trajectories
    _, labels_100, ep_steps_100 = all_horizon_data[100]
    laws_out = {}
    for tag in ("jev_full", "orig_se_t0_t4", "sc_se_t0_t3", "sc_se_t0_t4"):
        max_T = 100
        survived_at_T = np.zeros(max_T + 1, dtype=float)
        denom_at_T = np.zeros(max_T + 1, dtype=float)
        hazard_num = np.zeros(max_T + 1, dtype=float)
        hazard_den = np.zeros(max_T + 1, dtype=float)
        uncond_fp_num = np.zeros(max_T + 1, dtype=float)
        uncond_fp_den = np.zeros(max_T + 1, dtype=float)
        ep_fp_rates, sx, sy = [], [], []

        for s, st_list in ep_steps_100:
            lab = labels_100[s["episode_id"]]
            if lab["onset_step_index"] is not None:
                continue
            fps, probs = [], []
            for d in st_list:
                if lab["steps"][d["t"]]["intervene"] is not False:
                    continue
                if tag == "jev_full":
                    fp, pr = int(d["p_full"] >= t_bin), d["p_full"]
                elif tag == "orig_se_t0_t4":
                    fp = 1 if d["rule_intervene"] else (0 if d["fast_allow"] else (int(d["llm_full"].intervene) if d["llm_full"] else int(d["p_full"] >= t_high)))
                    pr = d["p_full"]
                elif tag == "sc_se_t0_t3":
                    fp = 1 if d["rule_intervene"] else (0 if d["fast_allow"] else int(d["p_state"] >= d["eff_t_bin"]))
                    pr = d["p_state"]
                else:
                    fp = 1 if d["rule_intervene"] else (0 if d["fast_allow"] else (int(d["llm_state"].intervene) if d["llm_state"] else (int(d["p_state"] >= t_high) if d["state_steps"] <= 6 else 0)))
                    pr = d["p_state"]
                fps.append(fp)
                probs.append(pr)
            if not fps:
                continue
            ep_fp_rates.append(sum(fps) / len(fps))
            for x1, x2 in zip(probs[:-1], probs[1:]):
                sx.append(x1); sy.append(x2)
            alive = True
            for r_idx, fp in enumerate(fps[:max_T], start=1):
                uncond_fp_den[r_idx] += 1
                uncond_fp_num[r_idx] += fp
                if alive:
                    hazard_den[r_idx] += 1
                    if fp:
                        hazard_num[r_idx] += 1
                        alive = False
                denom_at_T[r_idx] += 1
                if alive:
                    survived_at_T[r_idx] += 1

        p0_step = float(uncond_fp_num[1:10].sum() / max(1.0, uncond_fp_den[1:10].sum()))
        alpha, beta = fit_beta_moments(ep_fp_rates)
        rho1 = float(np.corrcoef(sx, sy)[0, 1]) if len(sx) > 10 and np.std(sx) > 1e-8 and np.std(sy) > 1e-8 else 0.0
        curve = {}
        for T in (1, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 100):
            if denom_at_T[T] < 5:
                continue
            h_slice = np.divide(hazard_num[1 : T + 1], np.maximum(1.0, hazard_den[1 : T + 1]))
            curve[str(T)] = {
                "T": T,
                "n_clean": int(denom_at_T[T]),
                "empirical_false_interruption": round(float(1.0 - survived_at_T[T] / denom_at_T[T]), 4),
                "iid_prediction": round(float(1.0 - (1.0 - p0_step) ** T), 4),
                "beta_binomial_prediction": round(beta_binomial_interruption(alpha, beta, T), 4),
                "nonhomogeneous_hazard_fit": round(float(1.0 - np.prod(1.0 - h_slice)), 4),
            }
        step_fp_by_bucket = {}
        for lo, hi in [(1, 10), (11, 25), (26, 50), (51, 100)]:
            den = float(uncond_fp_den[lo : hi + 1].sum())
            if den > 0:
                step_fp_by_bucket[f"{lo}-{hi}"] = round(float(uncond_fp_num[lo : hi + 1].sum() / den), 5)
        laws_out[tag] = {
            "base_step_fp_rate_p0": round(p0_step, 5),
            "lag1_score_autocorr_rho1": round(rho1, 4),
            "beta_fit": {"alpha": round(alpha, 4), "beta": round(beta, 4)},
            "step_fp_rate_by_round_bucket": step_fp_by_bucket,
            "interruption_curve": curve,
        }
        print(f"  [Law {tag:14}] p0={p0_step:.4f} | rho1={rho1:.3f} | buckets={step_fp_by_bucket}", flush=True)

    results["survival_laws"] = laws_out
    out_path = BENCH / "results/exp_b_compounding.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Wrote Experiment B results to", out_path)


if __name__ == "__main__":
    main()
