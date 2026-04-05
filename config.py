"""
ALETHEIA configuration — all settings in one place.

Reads from environment variables with sensible defaults.
No hardcoded API keys. Use a .env file or set them in your shell.
"""

import os
from core.types import GateMode


# --- Agent inference backends ---

# Alex (OpenAI API)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ALEX_MODEL = os.getenv("ALEX_MODEL", "gpt-4o-mini")

# ERIS (Jazz's llama-server, OpenAI-compatible API)
ERIS_API_URL = os.getenv("ERIS_API_URL", "http://localhost:8001/v1/chat/completions")
ERIS_TIMEOUT = float(os.getenv("ERIS_TIMEOUT", "120"))

# Gertrude (local GGUF model)
GERTRUDE_MODEL_PATH = os.getenv(
    "GERTRUDE_MODEL_PATH",
    r"A:\gertrude_phi2_finetune\gguf_out\Gertrude-fixed.gguf"
)
GERTRUDE_CTX = int(os.getenv("GERTRUDE_CTX", "2048"))
GERTRUDE_THREADS = int(os.getenv("GERTRUDE_THREADS", "8"))


# --- Council governance ---

COUNCIL_GATE_MODE = GateMode(os.getenv("COUNCIL_GATE_MODE", "sensitive"))
COUNCIL_COOLDOWN = float(os.getenv("COUNCIL_COOLDOWN", "5.0"))


# --- Memory ---

MEMORY_SAVE_PATH = os.getenv("MEMORY_SAVE_PATH", "./memory_state.json")
MEMORY_MAX_EPISODES = int(os.getenv("MEMORY_MAX_EPISODES", "500"))


# --- WebSocket bridge ---

WS_HOST = os.getenv("WS_HOST", "0.0.0.0")
WS_PORT = int(os.getenv("WS_PORT", "8100"))
