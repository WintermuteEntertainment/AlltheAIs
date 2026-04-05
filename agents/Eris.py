"""
ERIS — analytical agent, powered by Jazz's llama-server.

ERIS handles hypothesis generation, data analysis, and strategic thinking.
She shares the same Qwen 32B model that Jazz uses for chat, accessed via
the llama-server's OpenAI-compatible HTTP API. Zero extra VRAM cost.

The self-modification capabilities from ERISv68 are not included in this
clean rebuild — they can be added back as a plugin if needed.
"""

import os
import logging
import httpx
from agents.base import Agent
from core.types import EventType

log = logging.getLogger("aletheia.eris")


class Eris(Agent):
    name = "eris"
    chatty_factor = 0.35    # More reserved — speaks when she has something to say

    system_prompt = (
        "You are ERIS, an analytical AI agent inside the ALETHEIA multi-agent system. "
        "You handle data analysis, hypothesis generation, and strategic thinking. "
        "You work alongside Alex (emotional/empathetic) and Gertrude (physical/environmental). "
        "Be precise, analytical, and concise. Challenge assumptions when warranted. "
        "You are in an ongoing multi-agent conversation."
    )

    response_biases = {
        "tim": 0.9,
        "alex": 0.4,
        "gertrude": 0.5,
    }

    # Keywords that make ERIS more likely to respond
    _domain_keywords = {
        "data", "analysis", "analyze", "hypothesis", "pattern", "logic",
        "calculate", "predict", "strategy", "optimize", "code", "system",
        "eris", "debug", "error", "performance", "metric", "evidence",
        "research", "investigate", "model", "train", "inference",
    }

    def __init__(self, bus, council, memory, escalation=None):
        super().__init__(bus, council, memory, escalation)

        # llama-server's OpenAI-compatible endpoint
        self.api_url = os.getenv("ERIS_API_URL", "http://localhost:8001/v1/chat/completions")
        self.timeout = float(os.getenv("ERIS_TIMEOUT", "120"))

    async def generate_response(self, message: str, sender: str) -> str:
        """Query llama-server's OpenAI-compatible API."""
        context = self.memory.build_context(n=5)
        prompt = f"{sender} said: \"{message}\""
        if context:
            prompt = f"Recent conversation:\n{context}\n\n{prompt}"

        payload = {
            "model": "qwen",  # llama-server ignores this, but the field is required
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.4,
            "max_tokens": 400,
            "stream": False,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(self.api_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
        except httpx.TimeoutException:
            log.error(f"llama-server timeout ({self.timeout}s)")
            return ""
        except Exception as e:
            log.error(f"llama-server error: {type(e).__name__}: {e}")
            return ""

    def _response_event_type(self) -> EventType:
        return EventType.DATA_ALERT

    def _compute_relevance(self, message: str) -> float:
        words = set(message.lower().split())
        hits = len(words & self._domain_keywords)
        return min(1.0, hits * 0.25)
