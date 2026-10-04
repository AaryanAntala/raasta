"""Hash-chained audit log (PLAN §8.11; task E3).

Each entry is ``(seq, ts, actor, action, payload, prev_hash, hash)`` with ``hash = sha256(prev_hash +
canonical_json(entry without hash))``. Changing, removing or reordering any entry breaks every later hash, which
``verify`` detects. In the hosted demo each browser session has its own log in memory; the base results are never
changed by a review.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from collections import OrderedDict
from datetime import UTC, datetime
from typing import Any

GENESIS = "0" * 64


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def entry_hash(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    return hashlib.sha256((entry["prev_hash"] + canonical_json(body)).encode()).hexdigest()


class AuditLog:
    def __init__(self, max_entries: int = 500) -> None:
        self.entries: list[dict[str, Any]] = []
        self.max_entries = max_entries

    def append(
        self, actor: str, action: str, payload: dict[str, Any], now: datetime | None = None
    ) -> dict[str, Any]:
        if len(self.entries) >= self.max_entries:
            raise OverflowError("this session's audit log is full; reset the demo to start again")
        prev = self.entries[-1]["hash"] if self.entries else GENESIS
        entry = {
            "seq": len(self.entries) + 1,
            "ts": (now or datetime.now(UTC)).isoformat(timespec="seconds"),
            "actor": actor,
            "action": action,
            "payload": payload,
            "prev_hash": prev,
        }
        entry["hash"] = entry_hash(entry)
        self.entries.append(entry)
        return entry

    def verify(self) -> dict[str, Any]:
        """``{"valid": bool, "first_bad_seq": int | None, "n": int}``."""
        prev = GENESIS
        for i, e in enumerate(self.entries, start=1):
            if e.get("seq") != i or e.get("prev_hash") != prev or e.get("hash") != entry_hash(e):
                return {"valid": False, "first_bad_seq": i, "n": len(self.entries)}
            prev = e["hash"]
        return {"valid": True, "first_bad_seq": None, "n": len(self.entries)}


class SessionStore:
    """Per-session audit logs, oldest dropped first beyond ``max_sessions`` (bounded memory for a public demo)."""

    def __init__(self, max_sessions: int = 1000, max_entries: int = 500) -> None:
        self._logs: OrderedDict[str, AuditLog] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions, self.max_entries = max_sessions, max_entries

    @staticmethod
    def new_id() -> str:
        return secrets.token_urlsafe(24)

    def get(self, session_id: str) -> AuditLog:
        with self._lock:
            log = self._logs.get(session_id)
            if log is None:
                log = self._logs[session_id] = AuditLog(self.max_entries)
                while len(self._logs) > self.max_sessions:
                    self._logs.popitem(last=False)
            else:
                self._logs.move_to_end(session_id)
            return log

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._logs.pop(session_id, None)
