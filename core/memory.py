"""
SharedMemory — two-tier memory system for ALETHEIA agents.

Episodic: time-stamped event log (what happened, in order).
Semantic: structured per-agent knowledge (what each agent "knows").

All agents read from and write to the same memory instance,
giving them shared context for conversations.
"""

import json
import time
import logging
from pathlib import Path
from typing import Optional
from core.types import Event

log = logging.getLogger("aletheia.memory")


class SharedMemory:
    def __init__(self, max_episodic: int = 500):
        self.episodic: list[dict] = []
        self.semantic: dict[str, dict] = {}
        self._max_episodic = max_episodic
        self._save_path: Optional[Path] = None

    def remember(self, agent_name: str, event: Event, tags: Optional[dict] = None):
        """Record an event in episodic memory."""
        entry = {
            "agent": agent_name,
            "timestamp": event.timestamp,
            "source": event.source,
            "type": event.type.value,
            "data": event.data,
            "tags": tags or {},
        }
        self.episodic.append(entry)

        # Trim if over limit
        if len(self.episodic) > self._max_episodic:
            self.episodic = self.episodic[-self._max_episodic:]

    def recent(self, n: int = 5, agent: Optional[str] = None) -> list[dict]:
        """Get the last N memory entries, optionally filtered by agent."""
        if agent:
            filtered = [e for e in self.episodic if e["agent"] == agent]
            return filtered[-n:]
        return self.episodic[-n:]

    def update_semantic(self, agent_name: str, key: str, value):
        """Update an agent's structured knowledge."""
        if agent_name not in self.semantic:
            self.semantic[agent_name] = {}
        self.semantic[agent_name][key] = value

    def get_semantic(self, agent_name: str, key: str = None):
        """Get an agent's semantic knowledge (all or by key)."""
        agent_data = self.semantic.get(agent_name, {})
        if key:
            return agent_data.get(key)
        return agent_data

    def build_context(self, n: int = 5) -> str:
        """Build a conversation context string from recent memory.
        Used by agents to understand what's been said recently."""
        entries = self.recent(n)
        if not entries:
            return ""

        lines = []
        for e in entries:
            source = e.get("source", "unknown")
            data = e.get("data", "")
            lines.append(f"{source}: {data}")
        return "\n".join(lines)

    # --- Persistence ---

    def set_save_path(self, path: str | Path):
        self._save_path = Path(path)

    def save(self, path: Optional[str | Path] = None):
        p = Path(path) if path else self._save_path
        if not p:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "episodic": self.episodic,
            "semantic": self.semantic,
        }
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        log.info(f"Memory saved to {p}")

    def load(self, path: Optional[str | Path] = None):
        p = Path(path) if path else self._save_path
        if not p or not p.exists():
            log.info("No memory file found, starting fresh")
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        self.episodic = data.get("episodic", [])
        self.semantic = data.get("semantic", {})
        log.info(f"Memory loaded from {p} ({len(self.episodic)} episodes)")
