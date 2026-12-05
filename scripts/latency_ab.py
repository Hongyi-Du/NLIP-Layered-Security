"""Time the same judge prompts against a running server (A/B latency check).
    python scripts/latency_ab.py <base_url> <model> [n=60]"""
import json, statistics, sys, time
from openai import OpenAI
url, model = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 60
rows = [json.loads(l) for _, l in zip(range(n), open("data/qwen_sft/cal.jsonl"))]
c = OpenAI(base_url=url, api_key="x")
for r in rows[:3]:
    c.chat.completions.create(model=model, messages=r["messages"], max_tokens=96, temperature=0,
                              extra_body={"chat_template_kwargs": {"enable_thinking": False}})
ms, toks = [], []
for r in rows:
    t = time.perf_counter()
    o = c.chat.completions.create(model=model, messages=r["messages"], max_tokens=96, temperature=0,
                                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    ms.append((time.perf_counter() - t) * 1000); toks.append(o.usage.completion_tokens)
print(json.dumps({"model": model, "n": n, "ms_median": round(statistics.median(ms)), "completion_tokens_median": statistics.median(toks),
                  "ms_per_output_token": round(statistics.median(m / t for m, t in zip(ms, toks)), 1)}))
