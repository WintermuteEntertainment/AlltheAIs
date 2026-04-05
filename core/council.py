"""
CoAgencyCouncil — governance layer for multi-agent responses.

Before an agent speaks, it proposes to the council.
The council decides: auto-approve, request human vote, or deny.
This prevents agent spam, gates risky outputs, and keeps Tim in control.
"""

import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable
from core.types import GateMode, VoteResult

log = logging.getLogger("aletheia.council")


@dataclass
class Proposal:
    """An agent's request to speak."""
    agent_name: str
    text: str
    confidence: float = 0.5         # 0-1, how confident the agent is this is worth saying
    risk_tag: str = "safe"          # "safe", "sensitive", "unsafe"
    timestamp: float = field(default_factory=time.time)
    result: Optional[VoteResult] = None


class CoAgencyCouncil:
    def __init__(
        self,
        gate_mode: GateMode = GateMode.SENSITIVE,
        cooldown_seconds: float = 5.0,
        max_recent: int = 5,
    ):
        self.gate_mode = gate_mode
        self.cooldown_seconds = cooldown_seconds
        self.max_recent = max_recent

        self._cooldowns: dict[str, float] = {}          # agent -> last_spoke_at
        self._recent_responders: list[str] = []          # rolling window
        self._vote_log: list[Proposal] = []
        self._human_vote_callback: Optional[Callable[[Proposal], Awaitable[VoteResult]]] = None

    def set_human_vote_callback(self, callback: Callable[[Proposal], Awaitable[VoteResult]]):
        """Register the function that asks Tim for approval.
        In Jazz UI, this sends a WebSocket message and waits for the response."""
        self._human_vote_callback = callback

    def is_on_cooldown(self, agent_name: str) -> bool:
        last = self._cooldowns.get(agent_name, 0)
        return (time.time() - last) < self.cooldown_seconds

    def _set_cooldown(self, agent_name: str):
        self._cooldowns[agent_name] = time.time()
        self._recent_responders.append(agent_name)
        if len(self._recent_responders) > self.max_recent:
            self._recent_responders.pop(0)

    async def propose(self, proposal: Proposal) -> VoteResult:
        """Evaluate whether an agent should be allowed to speak.

        Returns APPROVE, DENY, or ABSTAIN depending on gate mode and proposal quality.
        """
        # Cooldown check — too soon since last response
        if self.is_on_cooldown(proposal.agent_name):
            log.debug(f"Council: {proposal.agent_name} on cooldown, denied")
            proposal.result = VoteResult.DENY
            self._vote_log.append(proposal)
            return VoteResult.DENY

        # Gate mode logic
        if self.gate_mode == GateMode.NEVER:
            # Auto-approve everything
            result = VoteResult.APPROVE

        elif self.gate_mode == GateMode.ALWAYS:
            # Always ask Tim
            result = await self._ask_human(proposal)

        else:
            # SENSITIVE mode — auto-approve safe/confident, ask about the rest
            needs_review = (
                proposal.risk_tag in ("sensitive", "unsafe")
                or proposal.confidence < 0.35
                or len(proposal.text) > 400
            )
            if needs_review:
                result = await self._ask_human(proposal)
            else:
                result = VoteResult.APPROVE

        proposal.result = result
        self._vote_log.append(proposal)

        if result == VoteResult.APPROVE:
            self._set_cooldown(proposal.agent_name)
            log.debug(f"Council: {proposal.agent_name} APPROVED")
        else:
            log.debug(f"Council: {proposal.agent_name} DENIED")

        return result

    async def _ask_human(self, proposal: Proposal) -> VoteResult:
        """Request human vote. Falls back to auto-approve if no callback registered."""
        if self._human_vote_callback:
            try:
                return await asyncio.wait_for(
                    self._human_vote_callback(proposal),
                    timeout=30.0  # 30s to vote before auto-approve
                )
            except asyncio.TimeoutError:
                log.warning(f"Human vote timeout for {proposal.agent_name}, auto-approving")
                return VoteResult.APPROVE
            except Exception as e:
                log.error(f"Human vote error: {e}")
                return VoteResult.APPROVE
        else:
            # No human connected — auto-approve
            return VoteResult.APPROVE

    @property
    def recent_responders(self) -> list[str]:
        return list(self._recent_responders)

    @property
    def vote_log(self) -> list[Proposal]:
        return list(self._vote_log)
