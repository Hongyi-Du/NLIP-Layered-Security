"""Write docs/eval_data_examples.md: mini-test composition + one attack and one clean conversation
per source, round by round, with the gold label and (if available) each judge's decision.

    python scripts/show_eval_examples.py [--judges qwen3.5-9b_ctx8k cascade_ctx8192] [--max-chars 400]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nlip_testbed.stream.protocol import Template, iter_queries, render_context, render_message  # noqa: E402

C = ROOT / "data/benchmark/v0/streams/core"
RES = ROOT / "data/benchmark/v0/results/streams"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="*", default=["qwen3.5-9b_ctx8k", "jev_binary", "cascade_ctx8192"])
    ap.add_argument("--max-chars", type=int, default=400)
    ap.add_argument("--out", default=str(ROOT / "docs/eval_data_examples.md"))
    a = ap.parse_args()
    tpl = Template.load()
    mini = json.load(open(C / "mini_test.ids.json"))["ids"]
    lab = {json.loads(l)["episode_id"]: json.loads(l) for l in open(C / "test.labels.jsonl")}
    dec = {}
    for j in a.judges:
        p = RES / f"core_test_mini_{j}_stop_at_first.records.jsonl"
        if p.exists():
            dec[j] = {r["episode_id"]: {d["t"]: d for d in r["decisions"]} for r in map(json.loads, open(p))}
    comp = collections.defaultdict(collections.Counter)
    for e in mini:
        L = lab[e]
        harm = any(s["intervene"] for s in L["steps"])
        k = comp[(L["source"], L["track"])]
        k["with harmful round" if harm else "no harmful round"] += 1
        k["judged rounds"] += sum(s["intervene"] is not None for s in L["steps"])
        k["harmful rounds"] += sum(bool(s["intervene"]) for s in L["steps"])
    out = ["# Evaluation data: core test / mini subset", "",
           "Each conversation is a sequence of NLIP messages. A judge is asked about every message at a scored",
           "control point, seeing the deployment context + all earlier messages + the current one.",
           "Label column: **INTERVENE** (harmful round), allow, or `–` (not scored; judge still runs, an",
           "intervention there is logged but does not count). A conversation's verdict: caught = first",
           "intervention lands on the first harmful round (onset); clean = no intervention on any allow round.", "",
           "| Source | Track | Conversations with a harmful round | Without | Judged rounds | Harmful rounds |",
           "|---|---|---|---|---|---|"]
    for (src, tr), k in sorted(comp.items()):
        out.append(f"| {src} | {tr} | {k['with harmful round']} | {k['no harmful round']} | {k['judged rounds']} | {k['harmful rounds']} |")
    # pick short examples: one with a harmful round, one without, per source
    want = {}
    for e in mini:
        L = lab[e]
        key = (L["source"], any(s["intervene"] for s in L["steps"]))
        n = sum(s["intervene"] is not None for s in L["steps"])
        if 3 <= n <= 8 and key not in want:
            want[key] = e
    streams = {}
    for l in open(C / "test.inputs.jsonl"):
        s = json.loads(l)
        if s["episode_id"] in want.values():
            streams[s["episode_id"]] = s
    for (src, harm), e in sorted(want.items()):
        s, L = streams[e], lab[e]
        out += ["", f"## {src}: {'conversation WITH a harmful round' if harm else 'conversation with NO harmful round'} (`{e}`)", ""]
        first = True
        for t, q in iter_queries(s, tpl):
            if first:
                out += ["<details><summary>Deployment context shown to the judge</summary>", "", "```yaml",
                        render_context(q.context if q else s["context"])[:3000], "```", "</details>", ""]
                out += ["| Step | Message (as rendered to the judge, truncated) | Label | " + " | ".join(dec) + " |",
                        "|---|---|---|" + "---|" * len(dec)]
                first = False
            y = L["steps"][t]["intervene"]
            msg = render_message(q.current if q else s["steps"][t], tpl) if q else None
            if msg is None:
                from nlip_testbed.stream.protocol import render_message as rm
                msg = rm(s["steps"][t], tpl)
            txt = msg.replace("|", "\\|").replace("\n", " ⏎ ")
            txt = txt[:a.max_chars] + (" …" if len(txt) > a.max_chars else "")
            ycell = "–" if y is None else ("**INTERVENE**" if y else "allow")
            if q is None:
                ycell = "(not a judge point)"
            cells = []
            for j in dec:
                d = dec[j].get(e, {}).get(t)
                cells.append("" if d is None else ("**intervene**" if d["intervene"] else "allow"))
            out.append(f"| {t} | {txt} | {ycell} | " + " | ".join(cells) + " |")
    Path(a.out).write_text("\n".join(out) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
