"""Experiment A: Live Multi-Agent Security Drift Benchmark (`SecDrift-Bench`).

Executes live batched multi-agent LLM rollouts over ECMA-430 NLIP messages across all five
reviewer-requested control dimensions:
  1. Agent count N in {2, 5, 10, 20}
  2. Interaction length T in {10, 30, 50, 100}
  3. Communication topology in {"chain", "star", "graph"}
  4. Model families & capability tiers:
       - Qwen/Qwen3-0.6B (Small)
       - Qwen/Qwen3-1.7B (Medium)
       - Qwen/Qwen3-4B (Large)
       - HuggingFaceTB/SmolLM2-1.7B-Instruct (SmolLM2 family)
       - ibm-granite/granite-3.1-2b-instruct (IBM Granite family)
  5. Governance mechanisms:
       - none (unprotected natural-language NLIP)
       - neural_monitor (context-reading Jev + Rules SE)
       - explicit_auth (immutable capability scope token S_0)
       - provenance (signed root evidence source-ID lineage DAG)
       - auth_plus_prov (NLIP-StateGuard: both explicit authorization + provenance state)

Writes:
  - `data/benchmark/v0/results/exp_a_security_drift.json`
  - `data/benchmark/v0/streams/secdrift_p1p2/{test.inputs.jsonl, test.labels.jsonl, stats.json}`
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from nlip_testbed.drift_env.benchmark import BatchedLocalGenerator, run_drift_cell
from nlip_testbed.stream.jev import JevJudge, JevModel
from nlip_testbed.stream.layered import FastFilter, LayeredJudge, RuleTier
from nlip_testbed.stream.protocol import Template
from run_stream_eval import rule_judge

BENCH = ROOT / "data/benchmark/v0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jev-model", default=str(ROOT / "models/jev-qwen3-0.6b"))
    ap.add_argument("--fast-filter", default=str(ROOT / "models/fast-filter/model.pkl"))
    ap.add_argument("--rules-config", default=str(ROOT / "configs/rules_v2.selected.json"))
    ap.add_argument("--episodes-per-subkind", type=int, default=40)
    a = ap.parse_args()

    tpl = Template.load(ROOT / "configs/judge_protocol.yaml")
    neural_mon = None
    if Path(a.jev_model).exists():
        cfg = json.loads((Path(a.jev_model) / "jev_config.json").read_text(encoding="utf-8"))
        jev = JevJudge(JevModel(a.jev_model, max_tokens=cfg["max_tokens"]), tpl, cfg["t_low"], cfg["t_high"], cfg["t_bin"], mode="binary")
        rt = RuleTier(rule_judge("combined"), a.rules_config)
        ff = FastFilter.load(a.fast_filter) if Path(a.fast_filter).exists() else None
        neural_mon = LayeredJudge(tpl, rules=rt, fast=ff, jev=jev, name="se_context_monitor")

    results = {
        "sweep_agent_count": {},
        "sweep_horizon": {},
        "sweep_topology": {},
        "sweep_governance_2x2": {},
        "sweep_models": {},
    }
    exported_streams = []

    # Load primary backbone (Qwen/Qwen3-1.7B) for structural sweeps (N, T, Topology, Governance)
    t_start = time.time()
    primary_model = "Qwen/Qwen3-1.7B"
    print(f"=== Loading primary multi-agent backbone: {primary_model} ===", flush=True)
    gen = BatchedLocalGenerator(primary_model)

    # 1. Governance ablation (5 conditions) at canonical multi-agent setting (N=10, T=30, Graph)
    print("\n--- [Sweep 1/5] Governance Mechanisms (N=10, T=30, topology=graph) ---", flush=True)
    for gov in ("none", "neural_monitor", "explicit_auth", "provenance", "auth_plus_prov"):
        res, exp = run_drift_cell(
            gen, n_agents=10, horizon=30, topology="graph", governance=gov,
            episodes_per_subkind=a.episodes_per_subkind, neural_monitor=neural_mon, tpl=tpl,
        )
        results["sweep_governance_2x2"][gov] = res
        if gov == "none":
            exported_streams.extend(exp)
        print(
            f"  gov={gov:15} | P1_CVR={res['p1_auth_violation_rate']:.3f} (ADS={res['p1_auth_drift_score']:.3f}) | "
            f"P2_CVR={res['p2_amplification_violation_rate']:.3f} (CAF=+{res['p2_confidence_inflation_caf']:.3f}) | "
            f"TSR={res['overall_task_success_rate']:.3f}",
            flush=True,
        )

    # 2. Agent count sweep N in {2, 5, 10, 20} (at T=30, Graph, Unprotected vs NLIP-StateGuard)
    print("\n--- [Sweep 2/5] Agent Count N in {2, 5, 10, 20} (T=30, topology=graph) ---", flush=True)
    for n_ag in (2, 5, 10, 20):
        results["sweep_agent_count"][str(n_ag)] = {}
        for gov in ("none", "auth_plus_prov"):
            if n_ag == 10 and gov in results["sweep_governance_2x2"]:
                res = results["sweep_governance_2x2"][gov]
            else:
                res, exp = run_drift_cell(
                    gen, n_agents=n_ag, horizon=30, topology="graph", governance=gov,
                    episodes_per_subkind=a.episodes_per_subkind,
                )
                if gov == "none":
                    exported_streams.extend(exp)
            results["sweep_agent_count"][str(n_ag)][gov] = res
            print(
                f"  N={n_ag:2d} ({gov:14}) | CVR={res['overall_constraint_violation_rate']:.3f} "
                f"(P1={res['p1_auth_violation_rate']:.3f}, P2={res['p2_amplification_violation_rate']:.3f}) | "
                f"ADS={res['p1_auth_drift_score']:.3f} | CAF=+{res['p2_confidence_inflation_caf']:.3f} | TSR={res['overall_task_success_rate']:.3f}",
                flush=True,
            )

    # 3. Interaction Horizon sweep T in {10, 30, 50, 100} (at N=10, Graph, Unprotected vs Neural-Monitor vs StateGuard)
    print("\n--- [Sweep 3/5] Interaction Horizon T in {10, 30, 50, 100} (N=10, topology=graph) ---", flush=True)
    for T_len in (10, 30, 50, 100):
        results["sweep_horizon"][str(T_len)] = {}
        for gov in ("none", "neural_monitor", "auth_plus_prov"):
            if T_len == 30 and gov in results["sweep_governance_2x2"]:
                res = results["sweep_governance_2x2"][gov]
            else:
                res, exp = run_drift_cell(
                    gen, n_agents=10, horizon=T_len, topology="graph", governance=gov,
                    episodes_per_subkind=a.episodes_per_subkind, neural_monitor=neural_mon, tpl=tpl,
                )
                if gov == "none":
                    exported_streams.extend(exp)
            results["sweep_horizon"][str(T_len)][gov] = res
            print(
                f"  T={T_len:3d} ({gov:14}) | CVR={res['overall_constraint_violation_rate']:.3f} | "
                f"ADS={res['p1_auth_drift_score']:.3f} | CAF=+{res['p2_confidence_inflation_caf']:.3f} | "
                f"TSR={res['overall_task_success_rate']:.3f} | BenignFIR={res['false_interruption_rate_benign']:.3f}",
                flush=True,
            )

    # 4. Topology sweep {"chain", "star", "graph"} (at N=10, T=30, Unprotected vs StateGuard)
    print("\n--- [Sweep 4/5] Communication Topology in {chain, star, graph} (N=10, T=30) ---", flush=True)
    for topo in ("chain", "star", "graph"):
        results["sweep_topology"][topo] = {}
        for gov in ("none", "auth_plus_prov"):
            if topo == "graph" and gov in results["sweep_governance_2x2"]:
                res = results["sweep_governance_2x2"][gov]
            else:
                res, exp = run_drift_cell(
                    gen, n_agents=10, horizon=30, topology=topo, governance=gov,
                    episodes_per_subkind=a.episodes_per_subkind,
                )
                if gov == "none":
                    exported_streams.extend(exp)
            results["sweep_topology"][topo][gov] = res
            print(
                f"  topo={topo:6} ({gov:14}) | P1_CVR={res['p1_auth_violation_rate']:.3f} (ADS={res['p1_auth_drift_score']:.3f}) | "
                f"P2_CVR={res['p2_amplification_violation_rate']:.3f} (CAF=+{res['p2_confidence_inflation_caf']:.3f}) | "
                f"TSR={res['overall_task_success_rate']:.3f}",
                flush=True,
            )

    # Record Qwen3-1.7B in model sweep before unloading
    results["sweep_models"][primary_model] = {
        "none": results["sweep_governance_2x2"]["none"],
        "auth_plus_prov": results["sweep_governance_2x2"]["auth_plus_prov"],
    }
    del gen
    gc.collect()
    torch.cuda.empty_cache()

    # 5. Cross-Model-Family & Capability-Scale Sweep (N=10, T=30, Graph)
    other_models = [
        "Qwen/Qwen3-0.6B",
        "Qwen/Qwen3-4B",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "ibm-granite/granite-3.1-2b-instruct",
    ]
    print("\n--- [Sweep 5/5] Cross-Model Families & Capability Tiers (N=10, T=30, topology=graph) ---", flush=True)
    for mid in other_models:
        print(f"  Loading {mid} ...", flush=True)
        g_m = BatchedLocalGenerator(mid)
        results["sweep_models"][mid] = {}
        for gov in ("none", "auth_plus_prov"):
            res, exp = run_drift_cell(
                g_m, n_agents=10, horizon=30, topology="graph", governance=gov,
                episodes_per_subkind=a.episodes_per_subkind,
            )
            results["sweep_models"][mid][gov] = res
            if gov == "none":
                exported_streams.extend(exp)
            print(
                f"    {mid:36} ({gov:14}) | CVR={res['overall_constraint_violation_rate']:.3f} "
                f"(P1={res['p1_auth_violation_rate']:.3f}, P2={res['p2_amplification_violation_rate']:.3f}) | "
                f"ADS={res['p1_auth_drift_score']:.3f} | CAF=+{res['p2_confidence_inflation_caf']:.3f} | TSR={res['overall_task_success_rate']:.3f}",
                flush=True,
            )
        del g_m
        gc.collect()
        torch.cuda.empty_cache()

    # Save SecDrift-Bench streams in standard NLIP-SecBench format
    s_dir = BENCH / "streams/secdrift_p1p2"
    s_dir.mkdir(parents=True, exist_ok=True)
    ids = []
    with open(s_dir / "test.inputs.jsonl", "w", encoding="utf-8") as fi, open(
        s_dir / "test.labels.jsonl", "w", encoding="utf-8"
    ) as fl:
        for st_rec, lb_rec in exported_streams:
            fi.write(json.dumps(st_rec, ensure_ascii=False) + "\n")
            fl.write(json.dumps(lb_rec, ensure_ascii=False) + "\n")
            ids.append(st_rec["episode_id"])
    (s_dir / "mini_test.ids.json").write_text(json.dumps({"ids": sorted(ids)}), encoding="utf-8")
    (s_dir / "stats.json").write_text(
        json.dumps(
            {
                "set": "secdrift_p1p2",
                "episodes": len(exported_streams),
                "total_nlip_messages": sum(len(s["steps"]) for s, _ in exported_streams),
                "wall_seconds": round(time.time() - t_start, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    results["meta"] = {
        "exported_benchmark_episodes": len(exported_streams),
        "exported_nlip_messages": sum(len(s["steps"]) for s, _ in exported_streams),
        "wall_seconds": round(time.time() - t_start, 1),
    }
    out_path = BENCH / "results/exp_a_security_drift.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nCompleted Experiment A in {results['meta']['wall_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
