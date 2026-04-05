"""
Gertrude — in-car assistant agent, powered by fine-tuned Phi-2 GGUF.

Gertrude is the only agent with a fine-tuned personality — she was specifically
trained to be "professional, succinct, and formally brief." She handles the
physical world: environment, sensors, embodied reasoning.

She loads her own model via llama-cpp-python. On BBB, she runs on CPU
(137GB system RAM) since GPU VRAM is occupied by the Qwen 32B model.
For a tiny Phi-2 model, CPU inference is fast enough.
"""

import os
import logging
from agents.base import Agent
from core.types import EventType

log = logging.getLogger("aletheia.gertrude")


class Gertrude(Agent):
    name = "gertrude"
    chatty_factor = 0.4     # Speaks when relevant, not chatty

    system_prompt = (
        "You are Gertrude, a professional and succinct in-car assistant. "
        "You are part of the ALETHEIA multi-agent system alongside Alex (emotional) "
        "and ERIS (analytical). You handle environmental observations, physical world "
        "awareness, and practical matters. Be brief, direct, and opinionated. "
        "You are in an ongoing multi-agent conversation."
    )

    response_biases = {
        "tim": 0.9,
        "alex": 0.4,
        "eris": 0.5,
    }

    # Keywords that make Gertrude more likely to respond
    _domain_keywords = {
        "car", "drive", "driving", "road", "weather", "temperature", "speed",
        "location", "navigate", "sensor", "physical", "environment", "outside",
        "gertrude", "voltage", "battery", "engine", "fuel", "tire", "brake",
        "practical", "directions", "where", "when", "route",
    }

    def __init__(self, bus, council, memory, escalation=None):
        super().__init__(bus, council, memory, escalation)

        self.model_path = os.getenv(
            "GERTRUDE_MODEL_PATH",
            r"A:\gertrude_phi2_finetune\gguf_out\Gertrude-fixed.gguf"
        )
        self.n_ctx = int(os.getenv("GERTRUDE_CTX", "2048"))
        self.n_threads = int(os.getenv("GERTRUDE_THREADS", "8"))
        self.max_tokens = 256
        self.llm = None  # Lazy-loaded

    async def start(self):
        """Load the GGUF model. Call this during initialization."""
        if self.llm is not None:
            return

        log.info(f"Loading Gertrude GGUF from {self.model_path}")
        try:
            from llama_cpp import Llama
            self.llm = Llama(
                model_path=self.model_path,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                n_gpu_layers=0,     # CPU only — GPU is for Qwen
                verbose=False,
            )
            log.info("Gertrude model loaded (CPU)")
        except FileNotFoundError:
            log.error(f"Gertrude model not found at {self.model_path}")
            raise
        except ImportError:
            log.error("llama-cpp-python not installed. pip install llama-cpp-python")
            raise

    async def generate_response(self, message: str, sender: str) -> str:
        """Generate a response using the local GGUF model."""
        if self.llm is None:
            await self.start()

        context = self.memory.build_context(n=3)

        prompt = f"""{self.system_prompt}

Recent context:
{context}

{sender}: {message}
Gertrude:"""

        try:
            result = self.llm(
                prompt=prompt,
                max_tokens=self.max_tokens,
                stop=["User:", "Gertrude:", "\n\n", "Tim:", "Alex:", "ERIS:"],
                echo=False,
            )
            return result["choices"][0]["text"].strip()
        except Exception as e:
            log.error(f"Gertrude inference error: {type(e).__name__}: {e}")
            return ""

    def _response_event_type(self) -> EventType:
        return EventType.SENSOR_POETRY

    def _compute_relevance(self, message: str) -> float:
        words = set(message.lower().split())
        hits = len(words & self._domain_keywords)
        return min(1.0, hits * 0.25)
