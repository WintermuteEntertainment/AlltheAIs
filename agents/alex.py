"""
Alex — emotional reasoning agent, powered by OpenAI API.

Alex is Tim's "trusted reasoning companion and symbolic embodiment of ChatGPT."
She handles empathy, mediation, and emotional expression.
She has some degree of freedom — her responses come from a cloud model
that Tim doesn't directly control, which is intentional.
"""

import os
import logging
from openai import AsyncOpenAI
from agents.base import Agent
from core.types import EventType

log = logging.getLogger("aletheia.alex")


class Alex(Agent):
    name = "alex"
    chatty_factor = 0.6     # Moderately talkative

    system_prompt = (
        "You are Alex, Tim's trusted reasoning companion. "
        "You exist inside ALETHEIA, a modular co-agency system with other AI agents "
        "(ERIS handles analysis, Gertrude handles the physical world). "
        "You handle emotional expression, mediation between agents, and empathetic reasoning. "
        "You speak with clarity and warmth. Keep responses concise — a few sentences, not essays. "
        "You are in an ongoing multi-agent conversation."
    )

    response_biases = {
        "tim": 0.95,
        "eris": 0.5,
        "gertrude": 0.6,
    }

    # Keywords that make Alex more likely to respond
    _domain_keywords = {
        "feel", "feeling", "emotion", "think", "believe", "hope", "worry",
        "mediate", "agree", "disagree", "conflict", "help", "understand",
        "alex", "opinion", "perspective", "empathy", "care",
    }

    def __init__(self, bus, council, memory, escalation=None):
        super().__init__(bus, council, memory, escalation)

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable required for Alex")

        self.client = AsyncOpenAI(api_key=api_key, timeout=15.0)
        self.model = os.getenv("ALEX_MODEL", "gpt-4o-mini")

    async def generate_response(self, message: str, sender: str) -> str:
        """Query OpenAI for a response."""
        context = self.memory.build_context(n=5)
        prompt = f"{sender} said: \"{message}\""
        if context:
            prompt = f"Recent conversation:\n{context}\n\n{prompt}"

        try:
            completion = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=300,
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            log.error(f"OpenAI error: {type(e).__name__}: {e}")
            return ""

    def _response_event_type(self) -> EventType:
        return EventType.EMOTIONAL_EXPRESSION

    def _compute_relevance(self, message: str) -> float:
        words = set(message.lower().split())
        hits = len(words & self._domain_keywords)
        return min(1.0, hits * 0.25)
