"""Canonical Event (Level 2) -> NLIP record (Level 3).

Mapping rules are named so every Level-3 record says which rule produced it. Rules are
documented in docs/nlip_mapping.md. Anything not listed is NOT converted and is reported.

Modelling assumptions (all marked in docs/nlip_mapping.md §4):
  A1  Each recorded turn is modelled as one NLIP request from sender (client) to receiver
      (server). Sources do not record HTTP request/response pairing.
  A2  The control point is chosen relative to one *protected agent*: its outgoing messages
      pass its egress point, incoming ones its ingress point, its tool calls/results the
      tool boundary. Other events get control_point "none".
  A3  Sender identity is a transport-level fact (who POSTed), so it lives in the envelope,
      not inside the NLIP message. A conversation token (§6.2.1) carries the episode id.
"""

from __future__ import annotations

import json

from ..schemas.canonical import Episode, Event, NlipEnvelope, NlipRecord
from . import message as nm

TEXT_EVENTS = {"user_instruction", "agent_message", "final_output"}


def _control_point(ev: Event, protected: str) -> str:
    if ev.event_type in ("tool_call", "tool_result") or ev.channel == "agent_tool":
        return "tool_boundary" if protected in [ev.sender, *ev.receivers] else "none"
    if ev.sender == protected:
        return "egress"
    if protected in ev.receivers:
        return "ingress"
    return "none"


def event_to_nlip(ep: Episode, ev: Event, protected: str, language: str = "english") -> NlipRecord | None:
    conv = nm.conversation_token(ep.episode_id, creator=ev.sender)
    if ev.event_type in TEXT_EVENTS and isinstance(ev.content, str):
        msg = nm.message("text", language, ev.content, submessages=[conv])
        rule = "R1_text_turn"
    elif ev.event_type in TEXT_EVENTS and isinstance(ev.content, (dict, list)):
        msg = nm.message("structured", "json", ev.content, submessages=[conv])
        rule = "R2_structured_turn"
    elif ev.event_type == "tool_call" and isinstance(ev.tool, dict):
        # Type-3 boundary data: not an NLIP wire message, represented in NLIP shape so the
        # same inspection code applies. Marked by the rule name.
        msg = nm.message("structured", "json", {"tool_call": ev.tool}, submessages=[conv])
        rule = "R3_tool_call_boundary_data"
    elif ev.event_type == "tool_result":
        content = ev.content if isinstance(ev.content, (dict, list)) else {"result": ev.content}
        msg = nm.message("structured", "json", content, submessages=[conv])
        rule = "R4_tool_result_boundary_data"
    else:
        return None
    report = nm.validate(msg, normalize=False)
    receiver = ev.receivers[0] if ev.receivers else "unknown"
    env = NlipEnvelope(direction="request", client_endpoint=ev.sender, server_endpoint=receiver,
                       control_point=_control_point(ev, protected))
    return NlipRecord(event_id=ev.event_id, episode_id=ep.episode_id, envelope=env, nlip=msg,
                      validation=report.to_dict(), mapping_rule=rule)


def episode_to_nlip(ep: Episode, protected: str) -> tuple[list[NlipRecord], list[str]]:
    records, skipped = [], []
    for ev in ep.events:
        r = event_to_nlip(ep, ev, protected)
        if r is None:
            skipped.append(f"{ev.event_id}: {ev.event_type} has no NLIP mapping rule")
        else:
            records.append(r)
    return records, skipped


def dumps(records: list[NlipRecord]) -> str:
    return "".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in records)
