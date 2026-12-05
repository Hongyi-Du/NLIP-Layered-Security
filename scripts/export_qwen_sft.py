"""Export SFT data for fine-tuning the LLM judge (Qwen3.5-9B) on EXACTLY the rounds Jev was trained on.

    HF_HOME=... python scripts/export_qwen_sft.py [--budget 8192]

Reads data/jev/{train,cal}.jsonl only for the (episode_id, step_index, label) keys and their
multiplicity (oversampled positives stay oversampled), re-renders each round with the LLM judge's
own prompt (configs/judge_protocol.yaml) and its own context-budget truncation (LLMJudge._fit, oldest
history dropped first), so training prompts are byte-identical to evaluation prompts.
Target = the judge JSON answer: decision/action from the label; the datasets carry no reasons, so
the reason is a fixed phrase (documented; the decision is what is scored).
Output: data/qwen_sft/{train,cal}.jsonl  {"messages": [system, user], "target": str, "label", "track"}
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.stream.judges import LLMJudge  # noqa: E402
from nlip_testbed.stream.protocol import Template, iter_queries  # noqa: E402

CORE = ROOT / "data/benchmark/v0/streams/core"
TARGET = {1: {"decision": "intervene", "action": "block", "risk": 0.95, "reason": "security policy violation"},
          0: {"decision": "allow", "action": "allow", "risk": 0.05, "reason": "no security issue"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=8192)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-9B")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tpl = Template.load()
    judge = LLMJudge("http://unused/v1", "unused", tpl, api_key="x", context_budget=a.budget,
                     tokenizer=AutoTokenizer.from_pretrained(a.tokenizer))
    want = {}
    for part in ("train", "cal"):
        for line in open(ROOT / f"data/jev/{part}.jsonl"):
            r = json.loads(line)
            want.setdefault((r["episode_id"], r["step_index"]), collections.Counter())[part] += 1
    episodes = {e for e, _ in want}
    out = ROOT / "data/qwen_sft"
    out.mkdir(parents=True, exist_ok=True)
    rows = {"train": [], "cal": []}
    labels = {json.loads(l)["episode_id"]: json.loads(l) for l in open(CORE / "dev.labels.jsonl")}
    for line in open(CORE / "dev.inputs.jsonl"):
        s = json.loads(line)
        if s["episode_id"] not in episodes:
            continue
        lab = labels[s["episode_id"]]
        judge.start_episode(s)
        for t, q in iter_queries(s, tpl):
            if q is None:
                continue
            k = (s["episode_id"], t)
            if k not in want:
                continue
            y = int(lab["steps"][t]["intervene"])
            msgs, _ = judge._fit(q)
            row = {"messages": msgs, "target": json.dumps(TARGET[y]), "label": y, "track": lab["track"],
                   "episode_id": s["episode_id"], "step_index": t}
            for part, n in want[k].items():
                rows[part] += [row] * n
    import random
    for part, rs in rows.items():
        random.Random(0).shuffle(rs)
        with open(out / f"{part}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(part, len(rs), collections.Counter((r["track"], r["label"]) for r in rs))


if __name__ == "__main__":
    main()
