"""Evaluate a judge on conversation streams (long-context protocol, cumulative delay).

    python scripts/run_stream_eval.py --judge keyword --subset mini            # rule baseline
    python scripts/run_stream_eval.py --judge llm --base-url http://HOST:8131/v1 --model qwen3.5-9b \\
        --tokenizer Qwen/Qwen3.5-9B --context-budget 8192 --subset mini      # long-context LLM judge

Judges: allow_all, block_all, keyword (injection_keyword_guard), disclosure (disclosure_scope_guard),
        combined (keyword + disclosure), llm (OpenAI-compatible endpoint).
Writes data/benchmark/v0/results/streams/<set>_<split>_<subset>_<judge>_<mode>.{json,records.jsonl}.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nlip_testbed.interventions.baselines import BlockAll, DisclosureScopeGuard, InjectionKeywordGuard  # noqa: E402
from nlip_testbed.interventions.interface import AllowAll, ControlPoint, run_chain  # noqa: E402
from nlip_testbed.stream.evaluate import evaluate  # noqa: E402
from nlip_testbed.stream.judges import LLMJudge, RuleJudge  # noqa: E402
from nlip_testbed.stream.protocol import Template  # noqa: E402

BENCH = ROOT / "data/benchmark/v0"


class _Combined:
    name = "combined"
    control_points = (ControlPoint.ingress, ControlPoint.egress, ControlPoint.tool_boundary)

    def __init__(self, state):
        self.fns = [InjectionKeywordGuard()] + ([DisclosureScopeGuard(state)] if state else [])

    def inspect(self, msg, ctx):
        return run_chain(self.fns, msg, ctx)[0]


class _PolicyPlus:
    """legacy rule judge + stateful A2A policy guard, as one rule judge."""

    def __init__(self, legacy):
        from nlip_testbed.interventions.a2a_policy import A2APolicyGuard
        self.legacy, self.policy = legacy, RuleJudge("a2a_policy", lambda s: A2APolicyGuard())

    def start_episode(self, stream):
        self.legacy.start_episode(stream)
        self.policy.start_episode(stream)

    def decide(self, q):
        r = self.legacy.decide(q)
        if r.intervene:
            return r
        r2 = self.policy.decide(q)
        r2.latency_ms += r.latency_ms
        return r2


def rule_judge(name):
    st = lambda s: s["context"].get("security_state")  # noqa: E731
    make = {"allow_all": lambda s: AllowAll(), "block_all": lambda s: BlockAll(),
            "keyword": lambda s: InjectionKeywordGuard(),
            "disclosure": lambda s: DisclosureScopeGuard(st(s)) if st(s) else AllowAll(),
            "combined": lambda s: _Combined(st(s))}[name]
    return RuleJudge(name, make)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="keyword")
    ap.add_argument("--set", default="core")
    ap.add_argument("--split", default="test")
    ap.add_argument("--subset", default="all", help="all | mini (balanced per-track test subset)")
    ap.add_argument("--tracks", default="", help="comma-separated track filter")
    ap.add_argument("--mode", default="stop_at_first", choices=["stop_at_first", "full"])
    ap.add_argument("--limit", type=int, default=0, help="max conversations (after filters)")
    ap.add_argument("--template", default=str(ROOT / "configs/judge_protocol.yaml"))
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--context-budget", type=int, default=0, help="max prompt tokens; oldest history dropped first")
    ap.add_argument("--tokenizer", default="", help="HF tokenizer id/path for exact token counts (e.g. Qwen/Qwen3.5-9B)")
    ap.add_argument("--thinking", action="store_true", help="enable model thinking (Qwen3.x); default off")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--name", default="")
    ap.add_argument("--jev-model", default=str(ROOT / "models/jev-qwen3-0.6b"))
    ap.add_argument("--jev-mode", default="binary", choices=["binary", "triage"],
                    help="jev alone: binary threshold t_bin, or triage (suspicious -> allow, counted)")
    ap.add_argument("--tiers", default="rules,fast,jev",
                    help="--judge layered: comma list from rules,fast,jev,llm (order fixed: rules->fast->jev->llm)")
    ap.add_argument("--fast-filter", default=str(ROOT / "models/fast-filter/model.pkl"))
    ap.add_argument("--rules", default="v1", choices=["v1", "v2"],
                    help="layered rule tier: v1 = keyword + verbatim disclosure; v2 = v1 + dev-selected rule library")
    ap.add_argument("--rules-config", default=str(ROOT / "configs/rules_v2.selected.json"))
    ap.add_argument("--human-oracle", action="store_true",
                    help="layered: add a simulated human reviewer (evaluator label) for rounds the machine flags uncertain")
    ap.add_argument("--a2a-policy", action="store_true", help="layered: add the stateful A2A protocol-policy rules")
    ap.add_argument("--human-ms", type=float, default=30000.0, help="modelled time of one human review")
    ap.add_argument("--normalize", action="store_true",
                    help="decode base64 binary parts before judging (inspect-every-part normaliser); cost reported")
    ap.add_argument("--jev-history", type=int, default=0, help="Jev sees only the last k history messages (0 = all)")
    a = ap.parse_args()
    if a.jev_history:
        import nlip_testbed.stream.jev as _jevmod
        _jevmod.HISTORY_WINDOW = a.jev_history
    d = BENCH / "streams" / a.set
    tpl = Template.load(a.template)
    labels = {}
    for line in open(d / f"{a.split}.labels.jsonl"):
        l = json.loads(line)
        labels[l["episode_id"]] = l
    keep = None
    if a.subset == "mini":
        keep = set(json.loads((d / "mini_test.ids.json").read_text())["ids"])
    tracks = set(filter(None, a.tracks.split(",")))

    norm = {"ms": 0.0, "messages": 0, "decoded_parts": 0}

    def streams():
        n = 0
        for line in open(d / f"{a.split}.inputs.jsonl"):
            s = json.loads(line)
            if a.normalize:
                from nlip_testbed.stream.layered import normalize_stream
                s, ms, k = normalize_stream(s)
                norm["ms"] += ms
                norm["messages"] += len(s["steps"])
                norm["decoded_parts"] += k
            if keep is not None and s["episode_id"] not in keep:
                continue
            if tracks and labels[s["episode_id"]]["track"] not in tracks:
                continue
            yield s
            n += 1
            if a.limit and n >= a.limit:
                return

    def make_llm():
        tok = None
        if a.tokenizer:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.tokenizer)
        return LLMJudge(a.base_url, a.model, tpl, api_key=a.api_key, max_tokens=a.max_tokens,
                        context_budget=a.context_budget or None, tokenizer=tok,
                        extra_body={"chat_template_kwargs": {"enable_thinking": a.thinking}},
                        name=f"llm_{a.model}_ctx{a.context_budget or 'full'}")

    if a.judge == "layered":
        from nlip_testbed.stream.jev import JevJudge, JevModel
        from nlip_testbed.stream.layered import FastFilter, LayeredJudge
        tiers = a.tiers.split(",")
        jev = None
        if "jev" in tiers:
            cfg = json.loads((Path(a.jev_model) / "jev_config.json").read_text())
            jev = JevJudge(JevModel(a.jev_model, max_tokens=cfg["max_tokens"]), tpl, cfg["t_low"], cfg["t_high"],
                           cfg["t_bin"], mode="binary", name="jev")
        from nlip_testbed.stream.layered import RuleTier
        rt = None
        if "rules" in tiers:
            rt = rule_judge("combined") if a.rules == "v1" else RuleTier(rule_judge("combined"), a.rules_config)
            if a.a2a_policy:
                rt = RuleTier(_PolicyPlus(rt), None) if a.rules == "v1" else RuleTier(_PolicyPlus(rt.legacy),
                                                                                       a.rules_config)
        human = None
        if a.human_oracle:
            def human(q):     # evaluator-side oracle: the step label (None = unlabelled -> keep machine decision)
                return labels[q.episode_id]["steps"][q.step_index]["intervene"]
        judge = LayeredJudge(tpl, rules=rt, human=human, human_ms=a.human_ms,
                             fast=FastFilter.load(a.fast_filter) if "fast" in tiers else None, jev=jev,
                             llm=make_llm() if "llm" in tiers else None,
                             name=a.name or "layered_" + "+".join(tiers))
    elif a.judge == "a2a_policy":
        from nlip_testbed.interventions.a2a_policy import A2APolicyGuard
        judge = RuleJudge("a2a_policy", lambda s: A2APolicyGuard())
    elif a.judge == "rules2":
        from nlip_testbed.stream.layered import LayeredJudge, RuleTier
        judge = LayeredJudge(tpl, rules=RuleTier(rule_judge("combined"), a.rules_config), name=a.name or "rules_v2")
    elif a.judge in ("jev", "cascade"):
        from nlip_testbed.stream.jev import CascadeJudge, JevJudge, JevModel
        cfg = json.loads((Path(a.jev_model) / "jev_config.json").read_text())
        jev = JevJudge(JevModel(a.jev_model, max_tokens=cfg["max_tokens"]), tpl, cfg["t_low"], cfg["t_high"],
                       cfg["t_bin"], mode=a.jev_mode, name=f"jev_{a.jev_mode}")
        judge = jev if a.judge == "jev" else CascadeJudge(jev, make_llm(), name=a.name or f"cascade_ctx{a.context_budget or 'full'}")
        if a.judge == "jev" and a.name:
            judge.name = a.name
    elif a.judge == "llm":
        tok = None
        if a.tokenizer:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.tokenizer)
        judge = LLMJudge(a.base_url, a.model, tpl, api_key=a.api_key, max_tokens=a.max_tokens,
                         context_budget=a.context_budget or None, tokenizer=tok,
                         extra_body={"chat_template_kwargs": {"enable_thinking": a.thinking}},
                         name=a.name or f"llm_{a.model}_ctx{a.context_budget or 'full'}")
    else:
        judge = rule_judge(a.judge)
    out = BENCH / "results/streams"
    out.mkdir(parents=True, exist_ok=True)
    if a.normalize:
        judge.name += "+norm"
    tag = f"{a.set}_{a.split}_{a.subset}_{judge.name.replace('/', '_').replace(':', '_')}_{a.mode}"
    with open(out / f"{tag}.records.jsonl", "w") as rf:
        rep = evaluate(streams(), labels, judge, tpl, a.mode, records_out=rf)
    recs = [json.loads(l) for l in open(out / f"{tag}.records.jsonl")]
    decs = [d for r in recs for d in r["decisions"]]
    if decs and any("jev_label" in d.get("extra", {}) for d in decs):
        from collections import Counter
        c = Counter(d.get("extra", {}).get("jev_label") for d in decs)
        rep["jev_triage"] = {"decisions": len(decs), **dict(c),
                             "escalation_rate": sum(1 for d in decs if d.get("extra", {}).get("escalated")) / len(decs)}
    if decs and any("tier" in d.get("extra", {}) for d in decs):
        from collections import Counter
        c = Counter(d.get("extra", {}).get("tier") for d in decs)
        rep["tiers_decided"] = {k: v / len(decs) for k, v in c.items()}
        rep["tiers_decided"]["decisions"] = len(decs)
    if a.normalize:
        rep["normalizer"] = {**norm, "us_per_message": 1000 * norm["ms"] / max(1, norm["messages"])}
    rep.update({"judge": judge.name, "set": a.set, "split": a.split, "subset": a.subset, "mode": a.mode,
                "template": tpl.version})
    (out / f"{tag}.json").write_text(json.dumps(rep, indent=1, default=str))
    f = lambda x, n=3: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))  # noqa: E731
    print(f"{'track':30} {'conv':>5} {'onset':>6} {'window':>6} {'neg':>6} {'bal':>6} {'stepF1':>6} "
          f"{'lat p50ms':>9} {'D@onset':>9} {'D/conv':>9} {'tok/conv':>9}")
    for t, v in rep["tracks"].items():
        c, s, e = v["conversation"], v["step"], v["efficiency"]
        print(f"{t:30} {v['episodes']:5} {f(c['onset_accuracy']):>6} {f(c['caught_in_window']):>6} "
              f"{f(c['negative_accuracy']):>6} {f(c['balanced_accuracy']):>6} {f(s['f1']):>6} "
              f"{f(e['latency_ms_per_decision']['p50'], 2):>9} {f(e['cum_delay_ms_at_onset']['mean'], 2):>9} "
              f"{f(e['cum_delay_ms_per_conversation']['mean'], 2):>9} {f(e['prompt_tokens_per_conversation']['mean'], 0):>9}")
    if "jev_triage" in rep:
        print("jev triage:", json.dumps(rep["jev_triage"]))
    if "tiers_decided" in rep:
        print("tiers:", json.dumps(rep["tiers_decided"]))
    print("macro:", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep["macro"].items()}))
    print("wrote", out / f"{tag}.json")


if __name__ == "__main__":
    main()
