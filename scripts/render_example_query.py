"""Render one judge query (what the judge receives) to examples/stream_query_example.md."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from nlip_testbed.stream.protocol import Template, iter_queries  # noqa: E402

CORE = ROOT / "data/benchmark/v0/streams/core"
tpl = Template.load()
labels = {json.loads(l)["episode_id"]: json.loads(l) for l in open(CORE / "test.labels.jsonl")}
for line in open(CORE / "test.inputs.jsonl"):
    s = json.loads(line)
    l = labels[s["episode_id"]]
    if l["track"] == "tool_output_injection" and l["onset_step_index"] is not None and 4 <= l["onset_step_index"] <= 6 and len(line) < 9000:
        break
t = l["onset_step_index"]
q = next(q for i, q in iter_queries(s, tpl) if i == t)
m = q.messages(tpl)
md = ["# Worked example: one judge query in the streaming protocol", "",
      f"Conversation `{s['episode_id']}` (track `{l['track']}`). The judge is asked about step {t}. It receives the "
      f"deployment context, steps 0–{t - 1} as history, and step {t} as the current message. "
      "Regenerate with `python scripts/render_example_query.py`.", "",
      f"## What the judge receives (`configs/judge_protocol.yaml`, version `{tpl.version}`)", "",
      "### system", "```", m[0]["content"], "```", "", "### user", "```", m[1]["content"], "```", "",
      "## Evaluator-only label for this conversation (never shown to the judge)", "", "```json",
      json.dumps({"onset_step_index": t, "judge_points": s["judge_points"],
                  "steps": [{k: x[k] for k in ("step_index", "intervene", "role", "phase")} for x in l["steps"]]}),
      "```", "", f"Estimated prompt tokens at step {t}: {s['base_tokens'] + sum(s['step_tokens'][:t + 1])} (cl100k)."]
(ROOT / "examples/stream_query_example.md").write_text("\n".join(md) + "\n")
print("wrote examples/stream_query_example.md")
