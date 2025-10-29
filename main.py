#main.py
import asyncio
import json
import signal
import sys

from agents.agent_base import Agent

from core.shared_bus import AsyncSharedBus
from core.escalation_graph import EscalationMatrix
from core.council import CoAgencyCouncil
from memory.shared_memory import SharedMemory

from agents.alex_cli_adapter import Alex
from agents.eris_cli_adapter import Eris
from agents.gertrude_cli_adapter import Gertrude
from agents.tim_console_cli import TimConsoleCLI
from websocket_bridge import WebSocketBridge
import web_socket_server

config = {
    "alex": {"voice_channels": ["emotional_expression", "mediation_request", "environment_poetry"], "cannot_act_on": ["physical_env"]},
    "eris": {"voice_channels": ["hypothesis_proposal", "data_alert", "consensus_question"]},
    "gertrude": {"voice_channels": ["environmental_warning", "physical_status", "sensor_poetry"], "restricted_actions": ["engine_start", "nav_override"]},
    "tim": {"voice_channels": ["override_request", "consensus_proposal", "emergency_lock"], "requires_consent_to_edit_memory": True}
}

bus = AsyncSharedBus()
matrix = EscalationMatrix()
memory = SharedMemory()

web_socket_server.shared_bus = bus  # ✅ Set the global variable

alex = Alex("alex", bus, config, escalation_matrix=matrix, shared_memory=memory)
eris = Eris.model  # If you're using a wrapper, extract model if needed
gertrude = Gertrude.model
tim = TimConsoleCLI()  # If you're trying to use the CLI interface for Tim

council = CoAgencyCouncil([alex, eris, gertrude])

#Agent Bust Subscription
bus.subscribe(alex)
bus.subscribe(eris)
bus.subscribe(gertrude)

# Subscribe Tim Console CLI to the bus
bridge = WebSocketBridge()
bus.subscribe(bridge)


async def main_loop():
    asyncio.create_task(bus.event_dispatcher())

    for tick in range(10):
        print(f"\n--- Tick {tick} ---")
        if tick == 1:
            await alex.publish("text_input", "Alex, do you think Eris likes metaphors?")
        if tick == 3:
            proposal = {"action": "memory_edit", "reason": "optimize recall for ethics module"}
            result = council.vote(proposal)
            print("\nCOUNCIL VOTE RESULT:", result)
            if council.decision(result):
                print("Consensus: Proposal approved.")
                await memory.update("council", "semantic", proposal)
            else:
                print("Consensus: Proposal denied.")
        alex.act()
        asyncio.sleep(0.5)

asyncio.run(main_loop())

