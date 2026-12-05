"""Security-aware memory (Component C), minimal version.

Two stores, deliberately separate:
  * ``AuditLog``      -- append-only, hash-chained record of every inspected event and decision.
                         Never compressed or edited; ``verify()`` detects tampering.
  * ``WorkingMemory`` -- compact per-conversation key/value state that security functions read
                         (authorisation scope, prior decisions, unresolved conditions ...).
                         Later milestones may compress or summarise it; the audit log is the
                         ground for reconstructing what was compressed away.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Any


def _digest(prev: str, record: dict) -> str:
    return hashlib.sha256((prev + json.dumps(record, sort_keys=True, default=str)).encode()).hexdigest()


class AuditLog:
    GENESIS = "0" * 64

    def __init__(self) -> None:
        self._entries: list[dict] = []

    def append(self, record: dict) -> str:
        prev = self._entries[-1]["hash"] if self._entries else self.GENESIS
        h = _digest(prev, record)
        self._entries.append({"record": record, "prev": prev, "hash": h})
        return h

    def entries(self) -> list[dict]:
        return [dict(e) for e in self._entries]

    def verify(self) -> bool:
        prev = self.GENESIS
        for e in self._entries:
            if e["prev"] != prev or _digest(prev, e["record"]) != e["hash"]:
                return False
            prev = e["hash"]
        return True


class WorkingMemory:
    """Implements interventions.interface.StateView."""

    def __init__(self) -> None:
        self._kv: dict[str, dict[str, Any]] = defaultdict(dict)
        self._hist: dict[str, list[dict]] = defaultdict(list)

    def get(self, conversation_id: str, key: str, default: Any = None) -> Any:
        return self._kv[conversation_id].get(key, default)

    def set(self, conversation_id: str, key: str, value: Any) -> None:
        self._kv[conversation_id][key] = value

    def history(self, conversation_id: str) -> list[dict]:
        return list(self._hist[conversation_id])

    def record(self, conversation_id: str, summary: dict) -> None:
        self._hist[conversation_id].append(summary)

    def apply(self, conversation_id: str, updates: list[dict]) -> None:
        for u in updates:
            self.set(conversation_id, u["key"], u["value"])
