"""
ALETHEIA event types and data structures.

Every message flowing through the system is an Event.
Agents publish and receive events through the AsyncSharedBus.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional
import time


class EventType(str, Enum):
    """What kind of message is this?"""

    # User/agent conversation
    TEXT_INPUT = "text_input"                    # Human or agent says something
    TEXT_RESPONSE = "text_response"              # Agent's reply

    # Agent-specific voice channels
    EMOTIONAL_EXPRESSION = "emotional_expression"    # Alex — feelings, empathy, mood
    DATA_ALERT = "data_alert"                        # ERIS — analysis, warnings, hypotheses
    SENSOR_POETRY = "sensor_poetry"                  # Gertrude — environment, physical world

    # Multi-agent coordination
    COUNCIL_PROPOSAL = "council_proposal"        # Agent requests permission to speak/act
    COUNCIL_VOTE = "council_vote"                # Vote on a proposal
    COUNCIL_DECISION = "council_decision"        # Final decision (approved/denied)

    # System
    AGENT_ONLINE = "agent_online"                # Agent came up
    AGENT_OFFLINE = "agent_offline"              # Agent went down
    AGENT_ERROR = "agent_error"                  # Something broke
    SYSTEM = "system"                            # System-level notifications


class GateMode(str, Enum):
    """When does the council require human approval?"""
    ALWAYS = "always"           # Every response needs Tim's OK
    SENSITIVE = "sensitive"     # Only risky/long/low-confidence responses
    NEVER = "never"             # Auto-approve everything


class VoteResult(str, Enum):
    APPROVE = "approve"
    DENY = "deny"
    ABSTAIN = "abstain"


@dataclass
class Event:
    """A single message on the bus."""
    source: str                         # Who sent it: "tim", "alex", "eris", "gertrude", "system"
    target: str                         # Who it's for: agent name or "all"
    type: EventType                     # What kind of event
    data: str                           # The actual content
    timestamp: float = field(default_factory=time.time)
    meta: dict = field(default_factory=dict)   # Optional: confidence, risk_tag, roll, etc.

    def to_dict(self) -> dict:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Event:
        d = d.copy()
        d["type"] = EventType(d["type"])
        return cls(**d)


# Agent color mapping for UI rendering
AGENT_COLORS = {
    "tim": "#4ade80",       # green
    "alex": "#22d3ee",      # cyan
    "eris": "#e879f9",      # magenta/purple
    "gertrude": "#facc15",  # yellow
    "system": "#94a3b8",    # gray
}

# Which event types each agent is allowed to publish
VOICE_CHANNELS = {
    "alex": {EventType.EMOTIONAL_EXPRESSION, EventType.TEXT_RESPONSE, EventType.COUNCIL_VOTE},
    "eris": {EventType.DATA_ALERT, EventType.TEXT_RESPONSE, EventType.COUNCIL_VOTE},
    "gertrude": {EventType.SENSOR_POETRY, EventType.TEXT_RESPONSE, EventType.COUNCIL_VOTE},
    "tim": {EventType.TEXT_INPUT, EventType.COUNCIL_VOTE, EventType.COUNCIL_DECISION},
}
