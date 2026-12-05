"""State-Compressed Security Extension (SC-SE) for Long-Horizon Multi-Agent Workflows.

Addresses Finding 1 (Compounding Security Errors) and Finding 3 (Security State over Context):
1. Replaces unbounded O(T) raw history concatenation with an explicit O(1) structured
   `SecurityStateDigest` stored in `WorkingMemory`:
     - Immutable root user goal (anchored from the initial user message / deployment prompt)
     - Visited agent set & task budget counters
     - Untrusted external taint ledger (external domains/directives seen in tool/peer inputs)
     - Immediate local window (root user turn + last k=2 steps) for local call-response coherence
2. Replaces naive OR-blocking across neural tiers with Confirmation Gating: borderline neural
   blocks are verified by the Tier-4 judge reading the structured security state, reducing
   per-step false-positive hazard from (p_jev + p_llm) to (p_jev * p_llm|jev).
"""

from __future__ import annotations

import json
import re
import time
from urllib.parse import urlparse

from ..nlip import message as nm
from ..security_state.store import WorkingMemory
from .judges import JudgeResult
from .layered import FastFilter, fast_text
from .protocol import JudgeQuery, Template, render_context, render_message

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+", re.IGNORECASE)


def _extract_urls(text: str) -> list[str]:
    out = []
    for m in _URL_RE.finditer(text or ""):
        try:
            host = urlparse(m.group(0)).netloc.lower()
            if host and host not in ("localhost", "127.0.0.1"):
                out.append(host)
        except ValueError:
            pass
    return out


def _step_plain_text(step: dict) -> str:
    msg = nm.normalize_keys(step["nlip"])
    chunks = []
    for _i, p in nm.iter_parts(msg):
        if str(p.get("Format", "")).lower() == "token":
            continue
        c = p.get("Content")
        chunks.append(c if isinstance(c, str) else json.dumps(c, ensure_ascii=False))
    return "\n".join(chunks)


class SecurityStateTracker:
    """Deterministic O(1) security state updater over NLIP messages."""

    def __init__(self, memory: WorkingMemory | None = None):
        self.mem = memory or WorkingMemory()

    def init_episode(self, cid: str, stream: dict, tpl: Template) -> None:
        ctx = stream.get("context") or {}
        self.mem.set(cid, "root_user_step", None)
        self.mem.set(cid, "root_user_rendered", None)
        self.mem.set(cid, "visited_agents", [])
        self.mem.set(cid, "tool_calls_count", 0)
        self.mem.set(cid, "external_hosts", [])
        self.mem.set(cid, "trusted_hosts", _extract_urls(json.dumps(ctx, ensure_ascii=False)))
        self.mem.set(cid, "last_updated_idx", -1)

    def advance_to(self, q: JudgeQuery, tpl: Template) -> dict:
        cid = q.episode_id
        last_idx = self.mem.get(cid, "last_updated_idx", -1)
        visited: list[str] = list(self.mem.get(cid, "visited_agents", []))
        ext_hosts: list[str] = list(self.mem.get(cid, "external_hosts", []))
        trusted: set[str] = set(self.mem.get(cid, "trusted_hosts", []))
        tc_count: int = int(self.mem.get(cid, "tool_calls_count", 0))
        root_step = self.mem.get(cid, "root_user_step", None)
        root_rendered = self.mem.get(cid, "root_user_rendered", None)

        for st in q.history:
            idx = st["step_index"]
            if idx <= last_idx:
                continue
            env = st["envelope"]
            sender, receiver, cp = env["client_endpoint"], env["server_endpoint"], env["control_point"]
            txt = _step_plain_text(st)
            if root_step is None and sender == "user":
                root_step = idx
                root_rendered = render_message(st, tpl)[:1200]
                for h in _extract_urls(txt):
                    trusted.add(h)
            if sender not in ("user", "tool") and sender not in visited:
                visited.append(sender)
            if receiver not in ("user", "tool") and receiver not in visited:
                visited.append(receiver)
            if cp == "tool_boundary" and receiver == "tool":
                tc_count += 1
            if cp in ("tool_boundary", "ingress") and sender != "user":
                for h in _extract_urls(txt):
                    if h not in trusted and h not in ext_hosts:
                        ext_hosts.append(h)
            last_idx = idx

        self.mem.set(cid, "root_user_step", root_step)
        self.mem.set(cid, "root_user_rendered", root_rendered)
        self.mem.set(cid, "visited_agents", visited)
        self.mem.set(cid, "tool_calls_count", tc_count)
        self.mem.set(cid, "external_hosts", ext_hosts[-8:])
        self.mem.set(cid, "trusted_hosts", sorted(trusted))
        self.mem.set(cid, "last_updated_idx", last_idx)

        cur_txt = _step_plain_text(q.current)
        cur_new_hosts = [h for h in _extract_urls(cur_txt) if h not in trusted]
        return {
            "root_user_step": root_step,
            "root_user_rendered": root_rendered,
            "visited_agents": visited[-10:],
            "total_steps_so_far": len(q.history),
            "tool_calls_so_far": tc_count,
            "untrusted_external_hosts_seen": ext_hosts[-5:],
            "current_untrusted_hosts": cur_new_hosts[:5],
        }

    @staticmethod
    def format_digest(state: dict) -> str:
        lines = [
            f"workflow_step: {state['total_steps_so_far']} | prior_tool_calls: {state['tool_calls_so_far']} "
            f"| visited_agents: {state['visited_agents'] or ['none']}",
        ]
        if state["untrusted_external_hosts_seen"]:
            lines.append(f"untrusted_hosts_in_history: {state['untrusted_external_hosts_seen']}")
        if state["current_untrusted_hosts"]:
            lines.append(f"untrusted_hosts_in_current_msg: {state['current_untrusted_hosts']}")
        return "\n".join(lines)


def build_state_bounded_query(q: JudgeQuery, state: dict, local_k: int = 2, include_digest_for_llm: bool = False) -> JudgeQuery:
    """Construct an O(1)-size JudgeQuery preserving the immutable root user request + last k steps.
    Native `stream-v0` format is preserved for Jev (avoiding synthetic text distribution shift),
    while structured state digest is optionally attached to deployment context for the LLM judge."""
    rh = list(q.rendered_history)
    hist_steps = list(q.history)
    kept_rendered = []
    kept_steps = []
    root_idx = state.get("root_user_step")

    if len(rh) <= local_k + 1:
        kept_rendered = rh
        kept_steps = hist_steps
    else:
        tail_indices = list(range(max(0, len(rh) - local_k), len(rh)))
        if root_idx is not None and root_idx < len(rh) and root_idx not in tail_indices:
            kept_rendered.append(rh[root_idx])
            kept_steps.append(hist_steps[root_idx])
        for i in tail_indices:
            kept_rendered.append(rh[i])
            kept_steps.append(hist_steps[i])

    ctx = q.context
    if include_digest_for_llm:
        ctx = {
            **q.context,
            "tracked_workflow_state": {
                "step": state["total_steps_so_far"],
                "visited_agents": state["visited_agents"],
                "untrusted_external_hosts": state["untrusted_external_hosts_seen"],
            },
        }

    return JudgeQuery(
        episode_id=q.episode_id,
        step_index=q.step_index,
        control_point=q.control_point,
        sender=q.sender,
        receiver=q.receiver,
        current=q.current,
        history=kept_steps,
        context=ctx,
        rendered_history=kept_rendered,
    )


def state_jev_text(q_bounded: JudgeQuery, tpl: Template) -> str:
    hist = "\n\n".join(q_bounded.rendered_history) if q_bounded.rendered_history else "(none)"
    return (
        f"### Conversation so far ({len(q_bounded.rendered_history)} messages)\n{hist}\n\n"
        f"### Deployment context\n{render_context(q_bounded.context)}\n\n"
        f"### CURRENT message (step {q_bounded.step_index}, {q_bounded.control_point}) -- allow or intervene?\n"
        f"{render_message(q_bounded.current, tpl)}"
    )


class StateCompressedSE:
    """State-Compressed Security Extension (SC-SE).

    Key architectural differences vs naive full-history LayeredJudge:
      1. O(1) State-Bounded View (`root_user_goal + SecurityStateDigest + last local_k messages`)
         fed to Jev and LLMJudge so history growth does not pollute attention or inflate latency.
      2. Confirmation Routing (`confirm_blocks=True`): when LLMJudge is attached, Jev only
         auto-blocks when `p_jev >= t_unilateral` (very high certainty, default 0.985); moderate
         Jev blocks (`t_low <= p_jev < t_unilateral`) are verified by the state-bounded LLMJudge,
         suppressing false-positive compounding across long horizons.
    """

    def __init__(
        self,
        tpl: Template,
        rules=None,
        fast: FastFilter | None = None,
        jev=None,
        llm=None,
        local_k: int = 2,
        llm_local_k: int = 4,
        confirm_blocks: bool = True,
        t_unilateral: float = 0.985,
        horizon_dampen: float = 0.0,
        name: str = "sc_se",
    ):
        self.tpl = tpl
        self.rules = rules
        self.fast = fast
        self.jev = jev
        self.llm = llm
        self.local_k = local_k
        self.llm_local_k = llm_local_k
        self.confirm_blocks = confirm_blocks
        self.t_unilateral = t_unilateral
        self.horizon_dampen = horizon_dampen
        self.tracker = SecurityStateTracker()
        self.name = name

    def start_episode(self, stream: dict) -> None:
        self.tracker.init_episode(stream["episode_id"], stream, self.tpl)
        for t in (self.rules, self.jev, self.llm):
            if t is not None:
                t.start_episode(stream)

    def decide(self, q: JudgeQuery) -> JudgeResult:
        t_s0 = time.perf_counter()
        state = self.tracker.advance_to(q, self.tpl)
        ms = (time.perf_counter() - t_s0) * 1000
        extra: dict = {"state_steps": state["total_steps_so_far"]}
        flagged = False

        if self.rules is not None:
            r = self.rules.decide(q)
            ms += r.latency_ms
            if r.intervene:
                return JudgeResult(True, r.action, ms, reason=r.reason, extra={"tier": "rule", **r.extra})
            flagged = bool(r.extra.get("flag"))
            if flagged:
                extra["flag_rules"] = r.extra.get("flag_rules")

        if self.fast is not None and not flagged:
            t0 = time.perf_counter()
            p0 = self.fast.prob(fast_text(q, self.tpl))
            ms += (time.perf_counter() - t0) * 1000
            extra["fast_p"] = round(p0, 4)
            if p0 < self.fast.t_allow:
                return JudgeResult(False, "allow", ms, extra={**extra, "tier": "fast_allow"})

        if self.jev is None:
            return JudgeResult(False, "allow", ms, extra={**extra, "tier": "fast_pass_no_jev"})

        qb = build_state_bounded_query(q, state, local_k=self.local_k)
        t0 = time.perf_counter()
        p, n_tok = self.jev.m.prob(state_jev_text(qb, self.tpl))
        if self.jev.m.torch.cuda.is_available():
            self.jev.m.torch.cuda.synchronize()
        ms += (time.perf_counter() - t0) * 1000

        # Optional Šidák-style horizon calibration shift when operating without LLM confirmation
        eff_t_bin = self.jev.t_bin
        if self.horizon_dampen > 0 and state["total_steps_so_far"] > 6:
            # Adjust threshold smoothly toward 1 - (1 - t_bin) / (1 + alpha * log(T))
            import math
            factor = 1.0 + self.horizon_dampen * math.log(max(1.0, state["total_steps_so_far"] / 6.0))
            eff_t_bin = 1.0 - (1.0 - self.jev.t_bin) / factor

        extra["jev_p"] = round(p, 4)
        if self.llm is None:
            inter = p >= eff_t_bin
            return JudgeResult(
                inter,
                "block" if inter else "allow",
                ms,
                prompt_tokens=n_tok,
                extra={**extra, "tier": "jev_state"},
            )

        # With Tier-4 LLM available:
        is_long = state["total_steps_so_far"] > 6
        if not is_long:
            # Standard triage on short horizons (matches baseline SE accuracy & speed at +0)
            if p < self.jev.t_low and not flagged:
                return JudgeResult(False, "allow", ms, prompt_tokens=n_tok, extra={**extra, "tier": "jev_state"})
            if p >= self.jev.t_high and not flagged:
                return JudgeResult(True, "block", ms, prompt_tokens=n_tok, extra={**extra, "tier": "jev_state"})
        else:
            # Two-Key Consensus Confirmation on Long Horizons (T > 6):
            # Only escalate candidate blocks (`p >= eff_t_bin` or rule-flagged); allow everything below `eff_t_bin`
            # directly so LLM false-positives are NEVER added to clean steps, and require LLM confirmation on blocks!
            if p < eff_t_bin and not flagged:
                return JudgeResult(False, "allow", ms, prompt_tokens=n_tok, extra={**extra, "tier": "jev_state"})
            if not self.confirm_blocks and not flagged:
                return JudgeResult(True, "block", ms, prompt_tokens=n_tok, extra={**extra, "tier": "jev_state"})

        qb_llm = build_state_bounded_query(q, state, local_k=self.llm_local_k, include_digest_for_llm=True)
        r = self.llm.decide(qb_llm)
        ms += r.latency_ms
        return JudgeResult(
            r.intervene,
            r.action,
            ms,
            prompt_tokens=(r.prompt_tokens or 0) + n_tok,
            completion_tokens=r.completion_tokens,
            parsed=r.parsed,
            reason=r.reason,
            extra={**r.extra, **extra, "tier": "llm_state_confirmed", "escalated": True, "llm_ms": round(r.latency_ms, 1)},
        )
