"""
ALETHEIA WebSocket Bridge — connects the agent bus to Jazz's frontend.

This is a FastAPI router that Jazz imports and mounts.
It provides:
  - WebSocket endpoint for real-time agent communication
  - REST endpoints for agent status and council interaction
  - The initialization logic that boots up the agent system

Usage in Jazz's router.py:
    from bridge import aletheia_router, start_aletheia
    app.include_router(aletheia_router, prefix="/agents")

    @app.on_event("startup")
    async def startup():
        await start_aletheia()
"""

import asyncio
import json
import logging
from typing import Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from core.types import Event, EventType, AGENT_COLORS, GateMode, VoteResult
from core.bus import AsyncSharedBus
from core.council import CoAgencyCouncil, Proposal
from core.memory import SharedMemory
from core.escalation import EscalationMatrix
from agents.alex import Alex
from agents.eris import Eris
from agents.gertrude import Gertrude
import config as cfg

log = logging.getLogger("aletheia.bridge")

# --- Shared state ---

bus = AsyncSharedBus()
council = CoAgencyCouncil(
    gate_mode=cfg.COUNCIL_GATE_MODE,
    cooldown_seconds=cfg.COUNCIL_COOLDOWN,
)
memory = SharedMemory(max_episodic=cfg.MEMORY_MAX_EPISODES)
escalation = EscalationMatrix()

agents: dict[str, object] = {}
_ws_clients: set[WebSocket] = set()
_bus_task: Optional[asyncio.Task] = None
_pending_votes: dict[float, asyncio.Future] = {}  # timestamp -> Future[VoteResult]


# --- FastAPI Router ---

aletheia_router = APIRouter(tags=["aletheia"])


@aletheia_router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """Real-time bidirectional channel between Jazz UI and ALETHEIA agents."""
    await ws.accept()
    _ws_clients.add(ws)
    log.info(f"WebSocket client connected ({len(_ws_clients)} total)")

    try:
        # Send current state on connect
        await ws.send_json({
            "type": "init",
            "agents": {
                name: {"online": True, "color": AGENT_COLORS.get(name, "#888")}
                for name in agents
            },
            "gate_mode": council.gate_mode.value,
            "recent_memory": memory.recent(10),
        })

        # Listen for messages from the frontend
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)

            if data.get("type") == "message":
                # User sent a message to agents
                event = Event(
                    source="tim",
                    target=data.get("target", "all"),
                    type=EventType.TEXT_INPUT,
                    data=data["text"],
                )
                await bus.publish(event)

            elif data.get("type") == "vote":
                # Human vote on a council proposal
                ts = data.get("proposal_timestamp")
                vote = VoteResult(data.get("vote", "approve"))
                future = _pending_votes.get(ts)
                if future and not future.done():
                    future.set_result(vote)

            elif data.get("type") == "set_gate_mode":
                council.gate_mode = GateMode(data["mode"])
                await _broadcast({"type": "gate_mode_changed", "mode": council.gate_mode.value})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.error(f"WebSocket error: {type(e).__name__}: {e}")
    finally:
        _ws_clients.discard(ws)
        log.info(f"WebSocket client disconnected ({len(_ws_clients)} remaining)")


@aletheia_router.get("/status")
async def agent_status():
    """Get current status of all agents and the council."""
    return {
        "agents": {
            name: {
                "online": True,
                "color": AGENT_COLORS.get(name, "#888"),
                "on_cooldown": council.is_on_cooldown(name),
            }
            for name in agents
        },
        "gate_mode": council.gate_mode.value,
        "recent_responders": council.recent_responders,
        "memory_episodes": len(memory.episodic),
        "ws_clients": len(_ws_clients),
    }


@aletheia_router.get("/memory")
async def get_memory(n: int = 20):
    """Get recent memory entries."""
    return {"entries": memory.recent(n)}


@aletheia_router.get("/council/log")
async def get_council_log(n: int = 20):
    """Get recent council vote log."""
    log_entries = council.vote_log[-n:]
    return {
        "entries": [
            {
                "agent": p.agent_name,
                "text": p.text[:200],
                "confidence": p.confidence,
                "risk_tag": p.risk_tag,
                "result": p.result.value if p.result else None,
                "timestamp": p.timestamp,
            }
            for p in log_entries
        ]
    }


# --- Bus → WebSocket broadcast ---

def _on_bus_event(event: Event):
    """Called for every event on the bus. Forwards to WebSocket clients."""
    if not _ws_clients:
        return

    msg = {
        "type": "agent_event",
        "event": event.to_dict(),
        "color": AGENT_COLORS.get(event.source, "#888"),
    }

    # Schedule the broadcast (we're called from sync context)
    asyncio.ensure_future(_broadcast(msg))


async def _broadcast(msg: dict):
    """Send a JSON message to all connected WebSocket clients."""
    dead = set()
    for ws in _ws_clients:
        try:
            await ws.send_json(msg)
        except Exception:
            dead.add(ws)
    _ws_clients -= dead


# --- Human vote callback (for council) ---

async def _human_vote_via_ws(proposal: Proposal) -> VoteResult:
    """Send a vote request to the Jazz UI and wait for the response."""
    if not _ws_clients:
        return VoteResult.APPROVE  # No UI connected, auto-approve

    # Create a future for the response
    future = asyncio.get_event_loop().create_future()
    _pending_votes[proposal.timestamp] = future

    # Send vote request to all clients
    await _broadcast({
        "type": "vote_request",
        "proposal": {
            "agent": proposal.agent_name,
            "text": proposal.text[:500],
            "confidence": proposal.confidence,
            "risk_tag": proposal.risk_tag,
            "timestamp": proposal.timestamp,
        },
    })

    try:
        result = await future
        return result
    finally:
        _pending_votes.pop(proposal.timestamp, None)


# --- Initialization ---

async def start_aletheia():
    """Boot up the ALETHEIA agent system. Call from Jazz's startup event."""
    global _bus_task

    log.info("Starting ALETHEIA agent system...")

    # Load memory from disk
    memory.set_save_path(cfg.MEMORY_SAVE_PATH)
    memory.load()

    # Create agents
    try:
        agents["alex"] = Alex(bus, council, memory, escalation)
        log.info("Alex initialized (OpenAI API)")
    except Exception as e:
        log.warning(f"Alex failed to init: {e} — running without Alex")

    agents["eris"] = Eris(bus, council, memory, escalation)
    log.info(f"ERIS initialized (llama-server at {cfg.ERIS_API_URL})")

    try:
        agents["gertrude"] = Gertrude(bus, council, memory, escalation)
        await agents["gertrude"].start()
        log.info("Gertrude initialized (GGUF model loaded)")
    except Exception as e:
        log.warning(f"Gertrude failed to init: {e} — running without Gertrude")

    # Subscribe agents to bus
    for agent in agents.values():
        bus.subscribe(agent)

    # Wire up bus → WebSocket forwarding
    bus.add_listener(_on_bus_event)

    # Wire up council → WebSocket human vote
    council.set_human_vote_callback(_human_vote_via_ws)

    # Start the bus dispatcher
    _bus_task = asyncio.create_task(bus.run())
    log.info(f"ALETHEIA running with agents: {list(agents.keys())}")


async def stop_aletheia():
    """Graceful shutdown. Call from Jazz's shutdown event."""
    log.info("Stopping ALETHEIA...")
    bus.stop()
    if _bus_task:
        _bus_task.cancel()
    memory.save()
    log.info("ALETHEIA stopped, memory saved")
