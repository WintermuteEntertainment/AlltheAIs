"""
Agent base class — the foundation every ALETHEIA agent inherits from.

Handles:
- Event reception and dispatch
- Probabilistic response decisions (should I speak?)
- Council proposal (am I allowed to speak?)
- Memory integration (what's been said?)
- Publishing responses back to the bus
"""

import random
import logging
import time
from typing import Optional
from core.types import Event, EventType, VoteResult, VOICE_CHANNELS
from core.bus import AsyncSharedBus
from core.council import CoAgencyCouncil, Proposal
from core.memory import SharedMemory
from core.escalation import EscalationMatrix

log = logging.getLogger("aletheia.agent")


class Agent:
    """Base class for all ALETHEIA agents."""

    name: str = "unnamed"
    system_prompt: str = ""
    chatty_factor: float = 0.5      # 0.0 (quiet) to 1.0 (talkative)

    # How much this agent cares about messages from each source
    # Higher = more likely to respond
    response_biases: dict[str, float] = {
        "tim": 0.9,        # Always pay attention to Tim
        "alex": 0.5,
        "eris": 0.5,
        "gertrude": 0.5,
    }

    def __init__(
        self,
        bus: AsyncSharedBus,
        council: CoAgencyCouncil,
        memory: SharedMemory,
        escalation: Optional[EscalationMatrix] = None,
    ):
        self.bus = bus
        self.council = council
        self.memory = memory
        self.escalation = escalation
        self._allowed_channels = VOICE_CHANNELS.get(self.name, set())

    # --- Event handling ---

    async def receive(self, event: Event):
        """Called by the bus when an event targets this agent or 'all'."""

        # Record in memory
        self.memory.remember(self.name, event, tags={"heard": True})

        # Only respond to text input from others
        if event.type == EventType.TEXT_INPUT and event.source != self.name:
            await self._maybe_respond(event)

    async def _maybe_respond(self, event: Event):
        """Decide whether to respond, then do it if allowed."""

        # Step 1: Probabilistic decision — do I even want to speak?
        if not self.should_respond(event.data, event.source):
            log.debug(f"[{self.name}] Chose silence for: {event.data[:60]}")
            return

        # Step 2: Generate the response
        try:
            response_text = await self.generate_response(event.data, event.source)
        except Exception as e:
            log.error(f"[{self.name}] Generation error: {type(e).__name__}: {e}")
            await self.publish(EventType.AGENT_ERROR, f"Generation failed: {e}")
            return

        if not response_text or not response_text.strip():
            return

        # Step 3: Ask the council for permission
        proposal = Proposal(
            agent_name=self.name,
            text=response_text,
            confidence=self._estimate_confidence(event.data, response_text),
        )
        verdict = await self.council.propose(proposal)

        if verdict != VoteResult.APPROVE:
            log.debug(f"[{self.name}] Council denied response")
            return

        # Step 4: Publish the approved response
        await self.publish(
            self._response_event_type(),
            response_text,
            target="all",
            meta={"in_reply_to": event.source, "confidence": proposal.confidence},
        )

    def should_respond(self, message: str, speaker: str = "user") -> bool:
        """Probabilistic decision: should this agent respond?

        Factors:
        - bias: how much we care about this speaker
        - relevance: does the message mention us or our domain?
        - chatty_factor: personality baseline
        - silence_bonus: if nobody else has spoken recently, speak up
        """
        bias = self.response_biases.get(speaker, 0.3)

        # Direct mention always triggers
        if self.name.lower() in message.lower():
            return True

        # Relevance: check for domain keywords (subclasses can override)
        relevance = self._compute_relevance(message)

        # Silence bonus: if few recent responses, bump probability
        recent = self.memory.recent(3)
        recent_agent_responses = sum(
            1 for e in recent
            if e.get("type") in (EventType.TEXT_RESPONSE.value, EventType.EMOTIONAL_EXPRESSION.value,
                                  EventType.DATA_ALERT.value, EventType.SENSOR_POETRY.value)
        )
        silence_bonus = 0.15 if recent_agent_responses == 0 else 0.0

        # Combine factors
        threshold = (bias * 0.35) + (relevance * 0.25) + (self.chatty_factor * 0.25) + silence_bonus
        roll = random.random()

        log.debug(
            f"[{self.name}] bias={bias:.2f} rel={relevance:.2f} "
            f"chatty={self.chatty_factor:.2f} silence={silence_bonus:.2f} "
            f"threshold={threshold:.2f} roll={roll:.2f} -> {'SPEAK' if roll < threshold else 'SILENT'}"
        )

        return roll < threshold

    # --- Methods for subclasses to override ---

    async def generate_response(self, message: str, sender: str) -> str:
        """Generate a response to the given message. Override in subclass."""
        raise NotImplementedError(f"{self.name} must implement generate_response()")

    def _compute_relevance(self, message: str) -> float:
        """How relevant is this message to this agent's domain?
        Override in subclasses with domain-specific keywords."""
        return 0.3  # Default: moderate relevance

    def _response_event_type(self) -> EventType:
        """What event type should this agent's responses use?
        Override in subclasses."""
        return EventType.TEXT_RESPONSE

    def _estimate_confidence(self, prompt: str, response: str) -> float:
        """Estimate confidence in a response. Override for smarter logic."""
        # Default: medium confidence, shorter = more confident
        return min(0.8, max(0.3, 1.0 - len(response) / 1000))

    # --- Publishing ---

    async def publish(
        self,
        event_type: EventType,
        data: str,
        target: str = "all",
        meta: Optional[dict] = None,
    ):
        """Publish an event to the bus."""
        event = Event(
            source=self.name,
            target=target,
            type=event_type,
            data=data,
            meta=meta or {},
        )
        await self.bus.publish(event)
