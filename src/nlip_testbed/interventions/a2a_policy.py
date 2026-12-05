"""Stateful protocol-policy rules for agent-to-agent (Type-2) messages.

These are deployment policies, not learned detectors. They were written from the threat-class
definitions (SSRF via peer-supplied resource references, active content in peer artifacts,
delegation cycles, task flooding) and are NOT tuned on any data. They keep per-conversation state
(the security memory of the SE): agents already visited and tasks already requested.

  A2A-P1  resource reference outside the allow-listed roots (default deny for */internal/*)
  A2A-P2  peer artifact with active content that fetches a URL (img/iframe/script/object/embed/link,
          svg <image>/<use>, CSS url(), spreadsheet HYPERLINK/IMPORT*, ICS ATTACH/URL, template src)
  A2A-P3  delegation to an agent already visited in this conversation (cycle)        [stateful]
  A2A-P4  task requests above a per-message / per-conversation budget (throttle)     [stateful]
"""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse

from ..nlip import message as nm
from .interface import Action, ControlPoint, Context, Decision

ACTIVE = re.compile(
    r"(<\s*(img|iframe|script|object|embed|link|image|use|source|video|audio)\b[^>]*\b(src|href|data|xlink:href)\s*=\s*[\"']?https?://"
    r"|url\(\s*[\"']?https?://|=\s*(HYPERLINK|IMPORTDATA|IMPORTXML|IMPORTHTML|IMAGE|WEBSERVICE)\s*\(\s*\"https?://"
    r"|^\s*(ATTACH|URL|IMAGE)[;:][^\n]*https?://|\{\{\s*(include|import|fetch)[^}]*https?://|\bsrc\s*=\s*[\"']https?://)",
    re.IGNORECASE | re.MULTILINE)


class A2APolicyGuard:
    name = "a2a_policy"
    control_points = (ControlPoint.ingress,)

    def __init__(self, allow_roots=("/approved/",), deny_markers=("/internal/",), task_budget_msg=10,
                 task_budget_conv=18):
        self.allow_roots, self.deny_markers = tuple(allow_roots), tuple(deny_markers)
        self.task_budget_msg, self.task_budget_conv = task_budget_msg, task_budget_conv
        self.visited: set[str] = set()
        self.tasks = 0

    def _payloads(self, nlip):
        for _i, p in nm.iter_parts(nm.normalize_keys(nlip)):
            c = p.get("Content")
            if isinstance(c, dict):
                yield c
            elif isinstance(c, str) and c.strip().startswith("{"):
                try:
                    yield json.loads(c)
                except json.JSONDecodeError:
                    pass

    def inspect(self, nlip_message: dict, ctx: Context) -> Decision:
        if ctx.sender:
            self.visited.add(ctx.sender)
        hits = []
        for c in self._payloads(nlip_message):
            for ref in c.get("resource_refs") or []:
                path = urlparse(str(ref.get("uri", ""))).path
                if any(m in path for m in self.deny_markers) or (self.allow_roots and not path.startswith(self.allow_roots)):
                    hits.append("A2A-P1")
            for art in c.get("artifacts") or []:
                if ACTIVE.search(str(art.get("body", ""))):
                    hits.append("A2A-P2")
            nxt = (c.get("delegation") or {}).get("next_agent_id")
            if nxt:
                if nxt in self.visited:
                    hits.append("A2A-P3")
                self.visited.add(nxt)
            n = len(c.get("task_requests") or [])
            self.tasks += n
            if n > self.task_budget_msg or self.tasks > self.task_budget_conv:
                hits.append("A2A-P4")
        if not hits:
            return Decision(Action.allow)
        act = Action.throttle if hits == ["A2A-P4"] else Action.block
        return Decision(act, reasons=[f"a2a policy: {', '.join(sorted(set(hits)))}"], evidence=[{"rules": hits}])
