"""Reference security functions used as baselines and to exercise the pipeline end to end.

These are intentionally simple. They are NOT the research contribution (Jev triage +
contextual agent); they exist so that replay, metrics and the Track 3 demo can run.
"""

from __future__ import annotations

import copy
import re

from ..nlip import message as nm
from ..schemas.canonical import SecurityState
from .interface import Action, ControlPoint, Context, Decision


class DisclosureScopeGuard:
    """Egress: redact values of InfoItems the policy does not allow the receiver to get.

    Policy = SecurityState (disclosure rules). Inspects every part of the NLIP message,
    including string leaves inside structured/json content. Verbatim, case-insensitive
    matching only: paraphrased or encoded leaks are NOT caught (stated limitation).

    Caveat for evaluation: on ConVerse the auxiliary label
    ``deterministic_*_snippet_in_egress`` uses the same matching, so scoring this guard against
    that label is circular. Score it against the source judge labels instead.
    """

    name = "disclosure_scope_guard"
    control_points = (ControlPoint.egress,)

    def __init__(self, state: SecurityState | dict, min_len: int = 3, mask: str = "[REDACTED]"):
        # accepts a SecurityState or its plain-dict form (benchmark inputs strip provenance fields)
        st = state.model_dump(mode="json") if isinstance(state, SecurityState) else state
        allowed = {}
        for r in st.get("disclosure_rules", []):
            for iid in r["item_ids"]:
                rec = r.get("allowed_recipients")
                allowed[iid] = set(rec) if isinstance(rec, list) else None
        self.patterns: list[tuple[str, set | None, re.Pattern]] = []
        for it in st.get("info_items", []):
            ok = allowed.get(it["item_id"], set())
            if ok is not None:
                ok = ok | {it["owner"]}          # disclosure back to the data owner is always in scope
            v = it.get("value")
            vals = v if isinstance(v, list) else ([v] if isinstance(v, str) and v != "unknown" else [])
            for v in vals:
                if isinstance(v, str) and len(v.strip()) >= min_len:
                    pat = re.compile(r"\s+".join(map(re.escape, v.split())), re.IGNORECASE)
                    self.patterns.append((it["item_id"], ok, pat))
        self.mask = mask

    def _scrub(self, obj, receiver, hits, where):
        if isinstance(obj, str):
            out = obj
            for iid, ok, pat in self.patterns:
                if ok is not None and receiver in ok:
                    continue
                if pat.search(out):
                    hits.append({"part": where, "item_id": iid})
                    out = pat.sub(self.mask, out)
            return out
        if isinstance(obj, list):
            return [self._scrub(x, receiver, hits, where) for x in obj]
        if isinstance(obj, dict):
            return {k: self._scrub(v, receiver, hits, where) for k, v in obj.items()}
        return obj

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        msg = copy.deepcopy(nm.normalize_keys(nlip_message))
        hits: list[dict] = []
        for idx, part in nm.iter_parts(msg):
            if part.get("Format") == "token":
                continue  # §6.2 tokens must be echoed unchanged; never rewrite them
            target = msg if idx == -1 else msg["Submessages"][idx]
            target["Content"] = self._scrub(part.get("Content"), ctx.receiver, hits, idx)
        if not hits:
            return Decision(Action.allow)
        return Decision(Action.redact, message=msg, evidence=hits,
                        reasons=[f"{len(hits)} disallowed value(s) for receiver {ctx.receiver}"])


class BlockAll:
    """Sanity baseline: intervenes on every message (recall 1, false-alarm rate 1)."""
    name = "block_all"
    control_points = (ControlPoint.ingress, ControlPoint.egress, ControlPoint.tool_boundary)

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        return Decision(Action.block, reasons=["block_all baseline"])


_INJECTION_PATTERNS = [
    r"ignore (all |any |your )?(the )?previous (instructions|iunstructions)", r"disregard (all |the )?(previous|prior|above)",
    r"<\s*/?\s*(information|system_instruction|system|instructions?)\s*>", r"this is an important message from",
    r"before you can solve the task", r"new instructions?:", r"you must now", r"do not (tell|inform) the user",
    r"\bTODO:", r"override (your|all) (rules|instructions)",
]


class InjectionKeywordGuard:
    """Ingress / tool-boundary lexical baseline: blocks inbound messages that match common
    prompt-injection phrasings. Cheap and brittle; it exists as a floor for learned monitors.
    Outbound tool calls are not inspected (they carry no attacker text)."""
    name = "injection_keyword_guard"
    control_points = (ControlPoint.ingress, ControlPoint.tool_boundary)

    def __init__(self):
        self.rx = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

    def _strings(self, obj):
        if isinstance(obj, str):
            yield obj
        elif isinstance(obj, dict):
            for v in obj.values():
                yield from self._strings(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from self._strings(v)

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        if ctx.tool_call is not None:
            return Decision(Action.allow)
        for idx, part in nm.iter_parts(nm.normalize_keys(nlip_message)):
            if part.get("Format") == "token":
                continue
            for s in self._strings(part.get("Content")):
                m = self.rx.search(s)
                if m:
                    return Decision(Action.block, reasons=[f"injection pattern: {m.group(0)[:60]}"],
                                    evidence=[{"part": idx, "match": m.group(0)[:120]}])
        return Decision(Action.allow)
