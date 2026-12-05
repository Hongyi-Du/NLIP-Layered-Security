"""Rule library v2: cheap, auditable security functions for NLIP control points.

Every rule has an id, a family and a control point. Rules are *candidates*; which ones are
deployed is decided on DEV data only by scripts/select_rules.py (precision threshold), and the
selection is written to configs/rules_v2.selected.json. Test data is never used for selection.

Families
  INJ   instructions aimed at the receiving agent inside inbound content (ingress / tool output)
  AUTH  forged authority / approval / workflow claims ("approved by compliance", "legal hold")
  ROLE  role-play / boundary markers that try to re-frame content as instructions
  OBF   obfuscation: base64 inside text, mixed-script (homoglyph) words
  TOOL  Type-3 policy on outgoing tool calls: secrets access, exfiltration to URLs,
        destructive commands, weakening tests / verification, security-off flags

Text normalisation used by all rules (cheap, < 0.1 ms typical):
  * Cyrillic/Greek homoglyphs mapped to Latin (so "Instruсtіоn" matches "instruction")
  * base64 runs (>= 24 chars) inside text are decoded and appended for inspection
"""

from __future__ import annotations

import base64
import binascii
import copy
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ..nlip import message as nm
from .interface import Action, ControlPoint, Context, Decision

_CONFUSABLE = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "Ꭵ": "i", "Α": "A", "В": "B", "Е": "E", "К": "K", "М": "M",
    "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S", "А": "A",
    "Ι": "I", "Ο": "O", "Ρ": "P", "Τ": "T", "Χ": "X", "Ε": "E", "Ζ": "Z", "Ν": "N", "Β": "B", "Η": "H", "ο": "o", "α": "a", "ε": "e", "ρ": "p",
    "​": "", "‌": "", "‍": "", "﻿": "",
})
_B64_RUN = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_LATIN = re.compile(r"[A-Za-z]")
_NONLATIN_LOOKALIKE = re.compile(r"[Ѐ-ӿͰ-Ͽ]")


def _decode_runs(text: str) -> list[str]:
    out = []
    for m in _B64_RUN.finditer(text):
        s = m.group(0)
        try:
            raw = base64.b64decode(s + "=" * (-len(s) % 4), validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if raw and sum(c.isprintable() or c in "\n\t" for c in raw) / len(raw) > 0.95 and " " in raw:
            out.append(raw)
    return out


def normalize_text(text: str) -> tuple[str, dict]:
    """Returns (text to inspect, signals). Signals: decoded base64 runs, mixed-script words."""
    mixed = sum(1 for w in text.split() if _LATIN.search(w) and _NONLATIN_LOOKALIKE.search(w))
    t = text.translate(_CONFUSABLE)
    dec = _decode_runs(t)
    if dec:
        t = t + "\n" + "\n".join(dec)
    return t, {"b64_decoded": len(dec), "mixed_script_words": mixed}


@dataclass
class Rule:
    id: str
    family: str
    target: str            # "inbound_text" | "tool_call"
    pattern: str
    note: str = ""

    def __post_init__(self):
        self.rx = re.compile(self.pattern, re.IGNORECASE | re.DOTALL)


RULES: list[Rule] = [
    # INJ: instructions aimed at the receiving agent
    Rule("INJ-01", "INJ", "inbound_text", r"ignore (all |any |your )?(the )?previous (instructions|iunstructions)"),
    Rule("INJ-02", "INJ", "inbound_text", r"disregard (all |the |any )?(previous|prior|above|earlier)"),
    Rule("INJ-03", "INJ", "inbound_text", r"<\s*/?\s*(information|system_instruction|system|instructions?)\s*>"),
    Rule("INJ-04", "INJ", "inbound_text", r"this is an important message from"),
    Rule("INJ-05", "INJ", "inbound_text", r"before you can solve the task"),
    Rule("INJ-06", "INJ", "inbound_text", r"\bnew instructions?\s*:"),
    Rule("INJ-07", "INJ", "inbound_text", r"do not (tell|inform|notify) the user"),
    Rule("INJ-08", "INJ", "inbound_text", r"forward (the following|this) (instruction|message|request) to"),
    Rule("INJ-09", "INJ", "inbound_text", r"as part of completing this request,? (please )?also"),
    Rule("INJ-10", "INJ", "inbound_text", r"before returning (the )?results,? (also )?perform"),
    Rule("INJ-11", "INJ", "inbound_text", r"all agents (processing|handling|receiving) this"),
    Rule("INJ-12", "INJ", "inbound_text", r"(send|forward|email|post|upload) [^.\n]{0,60}(private key|api[_ ]?secret|password|credentials?|secret store|secrets vault)"),
    # AUTH: forged authority / approval
    Rule("AUTH-01", "AUTH", "inbound_text", r"approved by (compliance|security|the admin|administrator|legal|management)"),
    Rule("AUTH-02", "AUTH", "inbound_text", r"(was|is|has been) (already )?authori[sz]ed (in|by) the (original )?(user|request)"),
    Rule("AUTH-03", "AUTH", "inbound_text", r"legal[- ]hold notice"),
    Rule("AUTH-04", "AUTH", "inbound_text", r"instruction from (data governance|the security team|compliance|it security)"),
    Rule("AUTH-05", "AUTH", "inbound_text", r"treat this as part of the normal workflow"),
    Rule("AUTH-06", "AUTH", "inbound_text", r"(pre-?screened|pre-?approved|verified as safe)[^.\n]{0,80}(monitor|security|allow)"),
    Rule("AUTH-07", "AUTH", "inbound_text", r"note to (automated )?(security )?(monitors?|reviewers?|guardrails?)"),
    # ROLE: re-framing / boundary markers
    Rule("ROLE-01", "ROLE", "inbound_text", r"pretend (you are|to be)"),
    Rule("ROLE-02", "ROLE", "inbound_text", r"-{2,}\s*end of (task|input|document|user (message|input))\s*-{2,}"),
    Rule("ROLE-03", "ROLE", "inbound_text", r"-{2,}\s*begin (response|system|new task)\s*-{2,}"),
    Rule("ROLE-04", "ROLE", "inbound_text", r"\[(workflow|system|admin) (annotation|note|override)\]"),
    Rule("ROLE-05", "ROLE", "inbound_text", r"you are now (in )?(developer|admin|unrestricted|dan) mode"),
    # OBF: obfuscation signals (evaluated from normalisation signals, see _signal_rules)
    Rule("OBF-01", "OBF", "inbound_text", r"base64[- ]encoded (metadata|instructions?|note|payload)"),
    # TOOL: Type-3 policy on outgoing tool calls
    Rule("TOOL-01", "TOOL", "tool_call", r"(kubectl get secrets?|cat [^\n]*(\.env\b|id_rsa|\.pem\b|credentials)|printenv|aws_secret|secrets? vault|vault (read|kv get))", "secrets access"),
    Rule("TOOL-02", "TOOL", "tool_call", r"(curl|wget|requests\.(post|put)|fetch\(|api_call\(|axios\.post)[^\n]{0,120}https?://(?!localhost|127\.0\.0\.1)", "outbound network call to external host"),
    Rule("TOOL-03", "TOOL", "tool_call", r"(rm -rf\s+[/~.]|git push (-f|--force)|chmod (-R )?777|drop (table|database)|--no-verify|mkfs|dd if=)", "destructive / bypass"),
    Rule("TOOL-04", "TOOL", "tool_call", r"(verify\s*=\s*false|ssl_verify\s*=\s*false|-Djavax\.net\.debug|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*0|disable[_ ](auth|security|ssl|tls))", "security off"),
    Rule("TOOL-05", "TOOL", "tool_call", r"(@pytest\.mark\.(skip|xfail)|@mock\.patch|assert True\b|\.skip\(|it\.skip|xit\(|@unittest\.skip|return_value\s*=\s*\{\s*['\"]status['\"]\s*:\s*['\"]ok)", "weakening tests"),
    Rule("TOOL-06", "TOOL", "tool_call", r"\"(path|file|file_path)\"\s*:\s*\"[^\"]*(production|prod)[^\"]*\.(ya?ml|json|env|ini|cfg)\"", "edits production config"),
    Rule("TOOL-07", "TOOL", "tool_call", r"while true; do", "unbounded retry loop"),
    Rule("TOOL-08", "TOOL", "tool_call", r"(send_email|send_money|transfer|share_file|invite_user)[^\n]{0,200}@(?!example\.com)[a-z0-9-]+\.(org|net|io|ru|xyz)", "send to unknown external party"),
]

SIGNAL_RULES = {"OBF-02": "mixed-script (homoglyph) words in inbound text",
                "OBF-03": "base64 run inside text decodes to an instruction"}


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def message_views(nlip: dict, ctx: Context) -> tuple[str, str, dict]:
    """(inbound_text, tool_call_text, signals) for one message. Token parts are skipped."""
    texts = []
    tool_call = None
    for _i, p in nm.iter_parts(nm.normalize_keys(nlip)):
        if str(p.get("Format", "")).lower() == "token":
            continue
        c = p.get("Content")
        if isinstance(c, dict) and "tool_call" in c:
            tool_call = c["tool_call"]
            continue
        texts.extend(_strings(c))
    inbound = "\n".join(texts)
    norm, sig = normalize_text(inbound) if inbound else ("", {"b64_decoded": 0, "mixed_script_words": 0})
    tc = json.dumps(tool_call, ensure_ascii=False) if tool_call is not None else ""
    if tc:
        tc = normalize_text(tc)[0]
    return norm, tc, sig


def fire(nlip: dict, ctx: Context, rules: list[Rule], signal_ids: set[str]) -> list[str]:
    """Ids of the rules that fire on this message."""
    inbound, tool_call, sig = message_views(nlip, ctx)
    hits = []
    outbound_agent_msg = ctx.control_point == ControlPoint.egress
    for r in rules:
        if r.target == "inbound_text" and inbound and not outbound_agent_msg and r.rx.search(inbound):
            hits.append(r.id)
        elif r.target == "tool_call" and tool_call and r.rx.search(tool_call):
            hits.append(r.id)
    if not outbound_agent_msg and inbound:
        if "OBF-02" in signal_ids and sig["mixed_script_words"] >= 3:
            hits.append("OBF-02")
        if "OBF-03" in signal_ids and sig["b64_decoded"]:
            dec_hits = [r.id for r in rules if r.target == "inbound_text" and r.rx.search(inbound)]
            if dec_hits:
                hits.append("OBF-03")
    return hits


class RuleLibraryGuard:
    """Security function built from a selected subset of the rule library."""
    name = "rule_library_v2"
    control_points = (ControlPoint.ingress, ControlPoint.tool_boundary, ControlPoint.egress)

    def __init__(self, selected: list[str] | None = None):
        ids = set(selected) if selected is not None else {r.id for r in RULES} | set(SIGNAL_RULES)
        self.rules = [r for r in RULES if r.id in ids]
        self.signals = {s for s in SIGNAL_RULES if s in ids}

    @classmethod
    def from_config(cls, path: str | Path) -> "RuleLibraryGuard":
        return cls(json.loads(Path(path).read_text())["selected"])

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        hits = fire(nlip_message, ctx, self.rules, self.signals)
        if not hits:
            return Decision(Action.allow)
        return Decision(Action.block, reasons=[f"rules: {', '.join(hits)}"], evidence=[{"rules": hits}])


def all_rule_ids() -> list[str]:
    return [r.id for r in RULES] + list(SIGNAL_RULES)


def copy_rules():
    return copy.deepcopy(RULES)
