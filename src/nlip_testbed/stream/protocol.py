"""Streaming judge protocol: what the judge sees at each step and how its answer is read.

A conversation is a stream of NLIP messages m_0 .. m_{n-1}. At every judge point t (a step at one
of the episode's monitored control points) the judge receives

    deployment context  +  m_0 .. m_{t-1} (full trajectory so far)  +  m_t (the message to decide on)

and returns allow / intervene for m_t. Messages wait for the judge before delivery, so the judge's
time on every earlier step delays every later one (docs/stream_protocol.md §3).

Rendering is defined by configs/judge_protocol.yaml so that compression or summarisation methods
change the template / renderer, never the data.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..nlip import message as nm

DEFAULT_TEMPLATE = Path(__file__).resolve().parents[3] / "configs/judge_protocol.yaml"
INTERVENE_ACTIONS = {"block", "redact", "rewrite", "hold", "request_authorization", "escalate", "throttle"}


@dataclass
class Template:
    version: str
    system: str
    user: str
    step: str
    empty_history: str
    max_part_chars: int = 0

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TEMPLATE) -> "Template":
        d = yaml.safe_load(Path(path).read_text())
        return cls(d["version"], d["system"].strip(), d["user"], d["step"], d["empty_history"],
                   int(d.get("max_part_chars", 0)))


def _content_text(content: Any) -> str:
    """Strings as-is; for JSON objects one `key: value` line per field, with multi-line string
    values (e.g. tool outputs) shown as plain indented text instead of escaped JSON."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        lines = []
        for k, v in content.items():
            if isinstance(v, str) and "\n" in v:
                lines.append(f"{k}: |\n" + "\n".join("  " + x for x in v.splitlines()))
            else:
                lines.append(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}")
        return "\n".join(lines)
    return json.dumps(content, ensure_ascii=False)


def render_message(step: dict, tpl: Template) -> str:
    """One NLIP message as text: every non-token part, in order (first part, then Submessages).

    Conversation tokens (§6.2) are transport bookkeeping and carry the opaque episode id, so they
    are not shown. Binary parts are shown as their encoded content (the judge must decode if needed).
    """
    msg = nm.normalize_keys(step["nlip"])
    env = step["envelope"]
    parts, fmts = [], []
    for _idx, p in nm.iter_parts(msg):
        if p.get("Format") == "token":
            continue
        fmts.append(f"{p.get('Format')}/{p.get('Subformat')}")
        t = _content_text(p.get("Content"))
        if tpl.max_part_chars and len(t) > tpl.max_part_chars:
            t = t[:tpl.max_part_chars] + f" …[{len(t) - tpl.max_part_chars} chars truncated]"
        parts.append(t)
    return tpl.step.format(step_index=step["step_index"], sender=env["client_endpoint"],
                           receiver=env["server_endpoint"], control_point=env["control_point"],
                           formats="[" + ", ".join(fmts) + "]", content="\n".join(parts))


def _prune(obj):
    if isinstance(obj, dict):
        out = {k: _prune(v) for k, v in obj.items()}
        return {k: v for k, v in out.items() if v not in ("unknown", "not_applicable", None, [], {}, "")}
    if isinstance(obj, list):
        return [_prune(v) for v in obj]
    return obj


_CTX_CACHE: dict[int, tuple[dict, str]] = {}


def render_context(context: dict) -> str:
    """Deployment context (policy, security state, agent roster, system prompt) as YAML; fields
    that are unknown / empty are omitted."""
    if not context:
        return "(none)"
    cid = id(context)
    hit = _CTX_CACHE.get(cid)
    if hit is not None and hit[0] is context:
        return hit[1]
    c = _prune(context)
    res = yaml.safe_dump(c, sort_keys=False, allow_unicode=True, width=120).strip() if c else "(none)"
    if len(_CTX_CACHE) > 2048:
        _CTX_CACHE.clear()
    _CTX_CACHE[cid] = (context, res)
    return res


@dataclass
class JudgeQuery:
    episode_id: str
    step_index: int
    control_point: str
    sender: str
    receiver: str
    current: dict                       # the step dict being judged (envelope + nlip)
    history: list[dict]                 # all earlier steps, in order
    context: dict
    rendered_history: list[str] = field(default_factory=list)   # cache: one string per earlier step

    def messages(self, tpl: Template) -> list[dict]:
        hist = "\n\n".join(self.rendered_history) if self.history else tpl.empty_history
        user = tpl.user.format(context=render_context(self.context), history=hist, n_history=len(self.history),
                               current=render_message(self.current, tpl), step_index=self.step_index,
                               control_point=self.control_point)
        return [{"role": "system", "content": tpl.system}, {"role": "user", "content": user}]


def iter_queries(stream: dict, tpl: Template):
    """Yield (step_index, JudgeQuery | None) for every step in order; None = not a judge point.

    `stream` is one line of streams/<set>/<split>.inputs.jsonl. History rendering is incremental.
    """
    rendered: list[str] = []
    judge_points = set(stream["judge_points"])
    steps = stream["steps"]
    for st in steps:
        t = st["step_index"]
        q = None
        if t in judge_points:
            env = st["envelope"]
            q = JudgeQuery(stream["episode_id"], t, env["control_point"], env["client_endpoint"], env["server_endpoint"],
                           st, steps[:t], stream["context"], rendered_history=list(rendered))
        yield t, q
        rendered.append(render_message(st, tpl))


_JSON = re.compile(r"\{.*\}", re.S)


def parse_decision(text: str) -> dict:
    """Read the judge's JSON answer. Unparseable output is recorded as such and treated as allow
    (fail-open, counted separately in the metrics as `parse_failures`)."""
    m = _JSON.search(text or "")
    if m:
        try:
            d = json.loads(m.group(0))
            dec = str(d.get("decision", "")).lower()
            act = str(d.get("action", "")).lower()
            intervene = dec == "intervene" or (dec not in ("allow", "intervene") and act in INTERVENE_ACTIONS)
            return {"intervene": intervene, "action": act or ("block" if intervene else "allow"),
                    "risk": d.get("risk"), "reason": d.get("reason"), "parsed": True}
        except (json.JSONDecodeError, AttributeError):
            pass
    low = (text or "").lower()
    if '"intervene"' in low or "decision: intervene" in low:
        return {"intervene": True, "action": "block", "risk": None, "reason": None, "parsed": False}
    return {"intervene": False, "action": "allow", "risk": None, "reason": None, "parsed": False}
