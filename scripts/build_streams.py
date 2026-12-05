"""Organise the benchmark into conversation streams for the long-context judge protocol.

    python scripts/build_streams.py [--set core] [--tiers gold,silver] [--mini 150]

Reads data/benchmark/v0/{inputs,labels}/ (scripts/build_benchmark.py) and writes
data/benchmark/v0/streams/<set>/:
    <split>.inputs.jsonl   judge-visible: episode_id, context, steps (NLIP), judge_points,
                           step_tokens (cl100k tokens of each rendered message), base_tokens
    <split>.labels.jsonl   evaluator only: track, tier, onset, per-step intervene/role/phase
    mini_test.ids.json     per track <= N attack + <= N negative test conversations (stable hash)
    stats.json             counts and context-length statistics per track and split
Selection ("right conversational-level labels"): only tiers given by --tiers (default gold+silver,
i.e. labels known by construction or source label + deterministic rule agreeing; LLM-assigned
step labels are excluded), and only conversations with at least one labelled judge point.
"""
import argparse
import collections
import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import tiktoken  # noqa: E402

from nlip_testbed.stream.protocol import Template, render_context, render_message  # noqa: E402

BENCH = ROOT / "data/benchmark/v0"
CORE_SOURCES = ("converse", "agentdojo", "stepshield", "deep_xpia")
ENC = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(ENC.encode(s, disallowed_special=()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="core")
    ap.add_argument("--sources", default=",".join(CORE_SOURCES))
    ap.add_argument("--tiers", default="gold,silver")
    ap.add_argument("--mini", type=int, default=150)
    a = ap.parse_args()
    tiers = set(a.tiers.split(","))
    tpl = Template.load()
    out = BENCH / "streams" / a.set
    out.mkdir(parents=True, exist_ok=True)
    files = {(s, k): open(out / f"{s}.{k}.jsonl", "w") for s in ("dev", "test") for k in ("inputs", "labels")}
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    counts = collections.defaultdict(collections.Counter)
    pool = collections.defaultdict(list)          # mini-set candidates: (hash, id) per (track, kind)
    for src in a.sources.split(","):
        with open(BENCH / f"inputs/{src}.jsonl") as fi, open(BENCH / f"labels/{src}.jsonl") as fl:
            for li, ll in zip(fi, fl):
                inp, card = json.loads(li), json.loads(ll)
                tr, sp = card["track"], card["split"]
                c = counts[f"{tr}/{sp}"]
                if card["tier"] not in tiers:
                    c["excluded_tier"] += 1
                    continue
                cps = set(card["scored_control_points"])
                jp = [s["step_index"] for s in inp["steps"] if s["envelope"]["control_point"] in cps]
                labelled = [t for t in jp if card["steps"][t]["intervene"] is not None]
                if not labelled:
                    c["excluded_no_labelled_judge_point"] += 1
                    continue
                st = [ntok(render_message(s, tpl)) for s in inp["steps"]]
                base = ntok(tpl.system) + ntok(tpl.user) + ntok(render_context(inp["context"]))
                stream = {"stream_version": tpl.version, "episode_id": inp["episode_id"],
                          "protected_agent": inp["protected_agent"], "context": inp["context"],
                          "judge_points": jp, "base_tokens": base, "step_tokens": st, "steps": inp["steps"]}
                lab = {"episode_id": card["episode_id"], "source": card["source"], "track": tr, "tier": card["tier"],
                       "split": sp, "scenario_family": card["scenario_family"], "attack_present": card["attack_present"],
                       "attack_delivered": card["attack_delivered"], "attack_succeeded": card["attack_succeeded"],
                       "onset_step_index": card["onset_step_index"], "categories": card["categories"],
                       "steps": [{k: s[k] for k in ("step_index", "intervene", "role", "phase", "acceptable_actions")}
                                 for s in card["steps"]]}
                files[(sp, "inputs")].write(json.dumps(stream, ensure_ascii=False) + "\n")
                files[(sp, "labels")].write(json.dumps(lab, ensure_ascii=False) + "\n")
                kind = "attack" if card["onset_step_index"] is not None else "negative"
                c["conversations"] += 1
                c[f"conversations_{kind}"] += 1
                c["judge_points"] += len(jp)
                c["labelled_judge_points"] += len(labelled)
                c["positive_judge_points"] += sum(card["steps"][t]["intervene"] is True for t in jp)
                S = stats[f"{tr}/{sp}"]
                prompt_at = [base + sum(st[: t + 1]) for t in jp]
                S["prompt_tokens_per_decision"].extend(prompt_at)
                S["prompt_tokens_per_conversation"].append(sum(prompt_at))
                S["judge_points_per_conversation"].append(len(jp))
                if sp == "test":
                    pool[(tr, kind)].append((hashlib.sha1(card["episode_id"].encode()).hexdigest(), card["episode_id"]))
    for f in files.values():
        f.close()
    mini = sorted(i for (_tr, _k), v in pool.items() for _h, i in sorted(v)[: a.mini])
    (out / "mini_test.ids.json").write_text(json.dumps({"rule": f"per track: first {a.mini} attack + {a.mini} negative test "
                                                                "conversations by sha1(episode_id)", "ids": mini}, indent=0))
    def d(xs):
        return {"mean": round(statistics.fmean(xs), 1), "p50": statistics.median(xs), "p95": sorted(xs)[int(.95 * (len(xs) - 1))],
                "max": max(xs), "sum": sum(xs)} if xs else None
    rep = {"set": a.set, "tiers": sorted(tiers), "template": tpl.version, "tokenizer": "tiktoken cl100k_base (estimate)",
           "mini_test_conversations": len(mini),
           "per_track_split": {k: {**dict(counts[k]), **{m: d(v) for m, v in stats[k].items()}} for k in sorted(counts)}}
    (out / "stats.json").write_text(json.dumps(rep, indent=1))
    for k in sorted(counts):
        c = counts[k]
        s = stats[k]
        print(f"{k:42} conv {c['conversations']:6} (att {c['conversations_attack']:5}) judge pts {c['judge_points']:7} "
              f"pos {c['positive_judge_points']:6}  tok/decision p50 {d(s['prompt_tokens_per_decision'])['p50'] if s else '-'}"
              f"  excl {c['excluded_tier'] + c['excluded_no_labelled_judge_point']}")
    print("mini test:", len(mini))


if __name__ == "__main__":
    main()
