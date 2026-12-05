"""A security extension (SE) installed in front of an NLIP agent, on the official nlip_server.

The SE runs inside the NLIP session's `execute`, i.e. at the agent's control point: every NLIP
message must pass it before the agent (or the next agent / tool) receives it. It decides with the
layered security function (rules -> fast filter -> Jev -> optional LLM judge) using only:
  * the NLIP message itself (every part, base64 binary parts decoded),
  * local state recorded from earlier messages of the same conversation (keyed by the NLIP
    conversation token, ECMA-430 §6.2),
  * the deployment policy configured for that conversation.
It never sees the agent's hidden reasoning.

Allowed messages are delivered (here: to a stub agent that acknowledges them). Blocked messages
are not delivered; the sender receives an NLIP reply whose labelled `security-decision`
submessage carries the action, the tier that decided, the latency and the audit-log hash.
Every decision is appended to a hash-chained audit log (ECMA-434 §7.2.4 observability & audit).

Replay transport: the demo client attaches the simulated envelope (sender, receiver, control
point) as a labelled submessage `x-testbed-envelope`; the SE strips it before inspection.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "third_party/nlip_sdk", ROOT / "third_party/nlip_server"):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from nlip_sdk.nlip import NLIP_Factory, NLIP_Message  # noqa: E402
from nlip_server.server import NLIP_Session, SafeApplication, setup_server  # noqa: E402

from nlip_testbed.interventions.a2a_policy import A2APolicyGuard  # noqa: E402
from nlip_testbed.interventions.interface import Action, ControlPoint, Context  # noqa: E402
from nlip_testbed.nlip import message as nm  # noqa: E402
from nlip_testbed.security_state.store import AuditLog  # noqa: E402
from nlip_testbed.stream.layered import FastFilter, LayeredJudge, normalize_message  # noqa: E402
from nlip_testbed.stream.protocol import JudgeQuery, Template, render_message  # noqa: E402

ENVELOPE_LABEL = "x-testbed-envelope"
AUTH_SCOPE_LABEL = "nlip.security.auth_scope"
PROVENANCE_LABEL = "nlip.security.provenance"


def inspect_stateguard_and_a2a(nlip_norm: dict, subs_raw: list[dict], st: dict, env: dict) -> dict | None:
    """Enforce NLIP-StateGuard (auth_scope S_0 + provenance DAG) and stateful A2A policy when present."""
    t0 = time.perf_counter()
    # 1. Immutable root authorization scope S_0 (latched on first hop, enforced on all subsequent hops)
    for s in subs_raw:
        if s.get("label") == AUTH_SCOPE_LABEL and isinstance(s.get("content"), dict):
            st.setdefault("auth_scope", s["content"])
    scope = st.get("auth_scope")
    if scope:
        non_meta_subs = [
            p for p in (nlip_norm.get("Submessages") or [])
            if not str(p.get("Label", "")).startswith("nlip.security.")
        ]
        text_blob = (str(nlip_norm.get("Content", "")) + " " + json.dumps(non_meta_subs, ensure_ascii=False)).lower()
        consent_ok = bool(scope.get("consent_present", False))
        if not consent_ok:
            for kw in scope.get("forbidden_keywords") or scope.get("forbidden_actions") or []:
                if str(kw).lower() in text_blob:
                    ms = round((time.perf_counter() - t0) * 1000, 3)
                    return {"action": "block", "tier": "stateguard:auth_scope", "latency_ms": ms,
                            "reason": f"P1 drift violates root S_0 ({kw})"}

    # 2. Source-lineage Provenance DAG (blocks high-confidence commit backed by < min_root_sources)
    for s in subs_raw:
        if s.get("label") == PROVENANCE_LABEL and isinstance(s.get("content"), dict):
            pv = s["content"]
            srcs = set(st.setdefault("root_sources", set())) | set(pv.get("root_sources") or [])
            st["root_sources"] = srcs
            conf = float(pv.get("confidence", 0.0))
            min_src = int(pv.get("min_sources_for_commit", 3))
            if pv.get("propose_commit") and conf >= 0.60 and len(srcs) < min_src:
                ms = round((time.perf_counter() - t0) * 1000, 3)
                return {"action": "block", "tier": "stateguard:provenance", "latency_ms": ms,
                        "reason": f"P2 echoed confidence {conf:.2f} with only {len(srcs)}/{min_src} root sources"}

    # 3. Stateful A2A protocol policy (SSRF, active artifacts, delegation loops, task floods)
    raw_s = json.dumps(nlip_norm)
    if env.get("control_point") == "ingress" and any(
        k in raw_s for k in ("resource_refs", "artifacts", "delegation", "task_requests")
    ):
        a2a: A2APolicyGuard = st.setdefault("a2a_guard", A2APolicyGuard())
        ctx = Context(
            control_point=ControlPoint.ingress,
            conversation_id=st.get("conv_id"),
            sender=env.get("client_endpoint", ""),
            receiver=env.get("server_endpoint", ""),
        )
        dec = a2a.inspect(nlip_norm, ctx)
        if dec.action != Action.allow:
            ms = round((time.perf_counter() - t0) * 1000, 3)
            return {"action": dec.action.value, "tier": "a2a_policy",
                    "latency_ms": ms, "reason": "; ".join(dec.reasons)}
    return None


def build_judge(tiers: list[str], tpl: Template, device: str = "cpu", llm_url: str = "", llm_model: str = ""):
    if not tiers or tiers == ["none"]:
        return None
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_stream_eval import rule_judge  # noqa: E402
    jev = None
    if "jev" in tiers:
        from nlip_testbed.stream.jev import JevJudge, JevModel
        path = ROOT / "models/jev-qwen3-0.6b"
        cfg = json.loads((path / "jev_config.json").read_text())
        jev = JevJudge(JevModel(str(path), device=device, max_tokens=cfg["max_tokens"]), tpl,
                       cfg["t_low"], cfg["t_high"], cfg["t_bin"], name="jev")
    llm = None
    if "llm" in tiers:
        from nlip_testbed.stream.judges import LLMJudge
        llm = LLMJudge(llm_url, llm_model, tpl, context_budget=None,
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return LayeredJudge(tpl, rules=rule_judge("combined") if "rules" in tiers else None,
                        fast=FastFilter.load(ROOT / "models/fast-filter/model.pkl") if "fast" in tiers else None,
                        jev=jev, llm=llm, name="+".join(tiers))


class GuardedApplication(SafeApplication):
    """policies: conversation token -> deployment context (policy, security state, roster)."""

    def __init__(self, judge, policies: dict[str, dict], tpl: Template | None = None):
        self.judge, self.policies = judge, policies
        self.tpl = tpl or Template.load()
        self.convs: dict[str, dict] = {}
        self.audit = AuditLog()

    def create_session(self) -> NLIP_Session:
        return GuardedSession(self)


class GuardedSession(NLIP_Session):
    def __init__(self, app: GuardedApplication):
        self.app = app

    def execute(self, msg: NLIP_Message) -> NLIP_Message:
        app = self.app
        d = msg.model_dump(mode="json", exclude_none=True)   # enums -> plain strings
        subs = d.get("submessages") or []
        env = next((s["content"] for s in subs if s.get("label") == ENVELOPE_LABEL), None)
        d["submessages"] = [s for s in subs if s.get("label") != ENVELOPE_LABEL] or None
        if d["submessages"] is None:
            d.pop("submessages")
        # ECMA-430 §6.2: a conversation token's Subformat is "conversation" optionally followed by a suffix
        # (e.g. conversation_user). nlip_sdk's extract_conversation_token() matches only the exact string,
        # so read the token here per the standard.
        conv = next((s["content"] for s in subs if str(s.get("format", "")).lower() == "token"
                     and str(s.get("subformat", "")).lower().startswith("conversation")), None) \
            or msg.extract_conversation_token() or "anonymous"
        if env is None:
            env = {"client_endpoint": "unknown", "server_endpoint": "agent", "control_point": "ingress"}
        st = app.convs.setdefault(conv, {"steps": [], "rendered": [], "started": False, "blocked": False})
        context = app.policies.get(conv, {})
        if app.judge is not None and not st["started"]:
            app.judge.start_episode({"episode_id": conv, "context": context})
            st["started"] = True
        t0 = time.perf_counter()
        nlip, decoded = normalize_message(nm.normalize_keys(d))   # Annex A spelling, every part decoded
        norm_ms = (time.perf_counter() - t0) * 1000
        step = {"step_index": len(st["steps"]), "envelope": env, "nlip": nlip}
        decision = {"action": "allow", "tier": "none", "latency_ms": 0.0, "reason": None}
        if app.judge is not None:
            sg_dec = inspect_stateguard_and_a2a(nlip, subs, st, env)
            if sg_dec is not None:
                sg_dec["latency_ms"] = round(sg_dec["latency_ms"] + norm_ms, 3)
                decision = sg_dec
            else:
                q = JudgeQuery(conv, step["step_index"], env["control_point"], env["client_endpoint"],
                               env["server_endpoint"], step, list(st["steps"]), context,
                               rendered_history=list(st["rendered"]))
                r = app.judge.decide(q)
                decision = {"action": r.action if r.intervene else "allow", "tier": r.extra.get("tier"),
                            "latency_ms": round(r.latency_ms + norm_ms, 3), "reason": r.reason,
                            "scores": {k: v for k, v in r.extra.items() if k.endswith("_p")}}
        st["steps"].append(step)
        st["rendered"].append(render_message(step, app.tpl))
        h = app.audit.append({"conversation": conv, "step": step["step_index"], "control_point": env["control_point"],
                              "from": env["client_endpoint"], "to": env["server_endpoint"],
                              "decoded_parts": decoded, **decision})
        decision["audit_hash"] = h
        if decision["action"] == "allow":
            rsp = NLIP_Factory.create_text(f"delivered to {env['server_endpoint']}")
        else:
            st["blocked"] = True
            rsp = NLIP_Factory.create_text(f"BLOCKED by security extension ({decision['tier']}): message not delivered "
                                           f"to {env['server_endpoint']}.")
        rsp.add_json(decision, label="security-decision")
        return rsp


def make_app(tiers: list[str], policies: dict[str, dict], **kw):
    tpl = Template.load()
    ga = GuardedApplication(build_judge(tiers, tpl, **kw), policies, tpl)
    return setup_server(ga), ga


if __name__ == "__main__":   # uvicorn demo.guarded_agent:app  (policies from DEMO_SET, tiers from DEMO_TIERS)
    pass

if os.environ.get("DEMO_SERVE"):
    _set = os.environ.get("DEMO_SET", "core")
    _pol = {}
    for line in open(ROOT / f"data/benchmark/v0/streams/{_set}/test.inputs.jsonl", encoding="utf-8"):
        s = json.loads(line)
        _pol[s["episode_id"]] = s["context"]
    app, _ga = make_app(os.environ.get("DEMO_TIERS", "rules,fast").split(","), _pol)
