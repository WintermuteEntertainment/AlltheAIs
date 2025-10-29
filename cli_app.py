#cli_app.py
import functools
import sys
import io
import os
import torch
import asyncio
import json
import signal
import sys
import time
import logging
import http
import websockets
import traceback
from calendar import c

from core.shared_bus import AsyncSharedBus
from core.escalation_graph import EscalationMatrix
from core.council import CoAgencyCouncil
from memory.shared_memory import shared_memory
from agents.alex_cli_adapter import AlexCLIWrapper
from agents.eris_cli_adapter import ErisCLIWrapper
from agents.gertrude_cli_adapter import GertrudeCLIWrapper
from core.web_socket_server import set_cli_instance, set_shared_bus
from core.web_socket_bridge import WebSocketBridge
from core.shared_state import council, shared_state
from colorama import Fore, Style, init

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("aletheia_debug.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("AletheiaCLI")

#init(autoreset=True)

class CLIOutput:
    def __init__(self, bus):
        self.bus = bus
        self.name = "cli_output"
        self.clean_mode = True  # Default: only show agent voices, not system/debug
        
        self.watch_agent = None

        self.agent_colors = {
            "alex": Fore.CYAN,
            "eris": Fore.MAGENTA,
            "gertrude": Fore.YELLOW,
            "tim": Fore.GREEN,
            "cli_output": Fore.WHITE,
            "default": Fore.LIGHTWHITE_EX
        }

        self.agent_symbols = {
            "alex": "💬",
            "eris": "🧠",
            "gertrude": "🚗",
            "tim": "👤",
            "cli_output": "🖥️",
            "default": "🤖"
        }

        self.allowed_types = [
            "emotional_expression",
            "data_alert",
            "sensor_poetry",
            "thought_response",
            "spontaneous_thought"
        ]

    def toggle_clean_mode(self):
        self.clean_mode = not self.clean_mode
        return self.clean_mode

    async def receive(self, event):

        try:
            msg_type = event.get("type", "unknown")
            agent = event.get("source", "unknown")
            message = str(event.get("data", "")).strip()

            if self.clean_mode and msg_type not in self.allowed_types:
                return  # Suppress non-voice traffic

            # If clean mode is off and metadata exists, print detailed debug
            if not self.clean_mode and "meta" in event:
                meta = event["meta"]
                debug_details = (
                    f"{Fore.LIGHTBLACK_EX}"
                    f"    [decision] threshold={meta.get('threshold'):.2f}, roll={meta.get('roll'):.2f}, "
                    f"bias={meta.get('bias'):.2f}, rel={meta.get('relevance'):.2f}, chatty={meta.get('chatty'):.2f} "
                    f"=> reason: {meta.get('reason_for_response', 'N/A')}"
                    f"{Style.RESET_ALL}"
                )
                print(debug_details)

            if self.clean_mode:
                logging.getLogger("tensorflow").setLevel(logging.WARNING)
                logging.getLogger("httpcore").setLevel(logging.ERROR)
                logging.getLogger("openai").setLevel(logging.ERROR)
                if event["source"] not in ["alex", "eris", "gertrude"] or event["type"] not in ["emotional_expression", "data_alert", "sensor_poetry"]:
                    return

            color = self.agent_colors.get(agent, self.agent_colors["default"])
            symbol = self.agent_symbols.get(agent, self.agent_symbols["default"])

            type_label = f"<{msg_type}>"
            formatted = f"{color}{symbol} [{agent}] {type_label} {message}{Style.RESET_ALL}"

            print(formatted)

            out_event = {
                "source": agent,
                "type": msg_type,
                "timestamp": event.get("timestamp"),
                "content": message,
            }
            # Only attach meta if present
            if "meta" in event:
                out_event["meta"] = event["meta"]

            #await broadcast_event(out_event)
            await self.bus.publish(out_event)
        except Exception as e:
            tb_str = traceback.format_exc()
            print(f"[{self.name}] ERROR: {type(e).__name__}: {e}")
            print(f"[{self.name}] Traceback:\n{tb_str}")
            print(f"{Fore.RED}[CLIOutput Error] {e}{Style.RESET_ALL}")

class TimConsoleCLI:
    def __init__(self):
        logger.info("Initializing Aletheia CLI...")
        self.name = "tim"
        self.bus = AsyncSharedBus()
        self.memory = shared_memory
        self.matrix = EscalationMatrix()
        self.memory.set_autosave_path("memory_state.json")
        model_path = r"A:\ERISPARENTDIRECTORY\LLMs\models\erisv2merged"
        if not os.path.exists(model_path):
            logger.error(f"Model path not found: {model_path}")
            raise FileNotFoundError(f"Model directory missing")
        logger.info("Core components initialized")

        self.config = {
            "alex": {"voice_channels": ["emotional_expression", "mediation_request", "environment_poetry"], "cannot_act_on": ["physical_env"]},
            "eris": {"voice_channels": ["hypothesis_proposal", "data_alert", "consensus_question"]},
            "gertrude": {"voice_channels": ["environmental_warning", "physical_status", "sensor_poetry"], "restricted_actions": ["engine_start", "nav_override"]},
            "tim": {"voice_channels": ["override_request", "consensus_proposal", "emergency_lock"], "requires_consent_to_edit_memory": True}
        }
        
        logger.info("Initializing agents...")
        try:
            self.agents = {
                "alex": AlexCLIWrapper(bus=self.bus, matrix=self.matrix, memory=self.memory, config=self.config["alex"]),
                "eris": ErisCLIWrapper(bus=self.bus, matrix=self.matrix, memory=self.memory, config=self.config["eris"]),
                "gertrude": GertrudeCLIWrapper(bus=self.bus, matrix=self.matrix, memory=self.memory, config=self.config["gertrude"])
            }

            logger.info("Agents initialized")

        except Exception as e:
            tb_str = traceback.format_exc()
            print(f"[{self.name}] ERROR: {type(e).__name__}: {e}")
            print(f"[{self.name}] Traceback:\n{tb_str}")
            logger.exception("Agent initialization failed")
            raise
        self.vote = None  # Placeholder for human vote callback

    async def initialize(self):
        self.bridge = WebSocketBridge(self.bus)

        for agent in self.agents.values():
            self.bus.subscribe(agent)

        self.output = CLIOutput(self.bus)
        self.bus.subscribe(CLIOutput(self.bus))

        # ✅ SINGLE call to initialize
        shared_state.initialize(agents=self.agents.values(), bridge_instance=self.bridge)
        print("✅ SharedState initialized with agents and bridge.")

        # Now check and set callback ONLY if council was created
        if shared_state.council is not None:
            shared_state.council.set_human_vote_callback(self.human_vote_callback)
        else:
            print("[Error] Council not initialized. Cannot set human vote callback.")

        # ✅ Set council reference on each agent
        for agent in self.agents.values():
            agent.agent.council = shared_state.council

        self.bus.subscribe(self.bridge)
        set_cli_instance(self)
        logger.info("Initialization complete.")

    async def start(self):
        # STEP 1: Initialize agents, output, bridge
        await self.initialize()

        # STEP 2: Register Ctrl+C shutdown
        signal.signal(signal.SIGINT, self.shutdown_handler)
        logger.info("Aletheia CLI initialized successfully")

        # STEP 3: Start event dispatcher – NOW self.output exists
        dispatcher_task = asyncio.create_task(self.bus.event_dispatcher(CLIOutput(self.bus)))
        logger.info("Bus event dispatcher started")

        # STEP 4: Subscribe CLI to bus
        self.bus.subscribe(self)

        print("Welcome to the Aletheia CLI. Type 'alex: Hello' or '!help'.")

        # STEP 5: Main input loop
        while True:
            try:
                line = await asyncio.get_event_loop().run_in_executor(None, input, "> ")
                await self.process_line(line)
            except EOFError:
                await self.shutdown()
            except Exception as e:
                tb_str = traceback.format_exc()
                print(f"[{self.name}] ERROR: {type(e).__name__}: {e}")
                print(f"[{self.name}] Traceback:\n{tb_str}")
                logger.exception("Error in main loop")

    async def process_line(self, line):
        if line.startswith("!"):
            await self.handle_command(line)
        elif ":" in line:
            agent_name, msg = line.split(":", 1)
            target = agent_name.strip().lower()
            message = msg.strip()

            event = {
                "source": "user",
                "target": target,
                "type": "text_input",
                "data": message,
                "timestamp": time.time()
            }

            if target == "all":
                print(f"[Info] Broadcasting to all agents: '{message}'")
            else:
                print(f"{Fore.LIGHTBLUE_EX}📝 [you ➜ {target}] '{message}'{Style.RESET_ALL}")

            await self.bus.publish(event)

    async def handle_command(self, line):
        command = line.strip().lower()
        logger.debug(f"Handling command: {command}")

        if command == "!help":
            print("\n🛠️  Available commands:")
            print("  !clean      - Toggle clean mode (only show key agent output)")
            print("  !verbose    - Disable clean mode and show all output")
            print("  !exit       - Exit the CLI safely\n")
            print("  !watch <agent> - Watch only the specified agent's output")
            print("  !unwatch    - Stop watching any specific agent")
            print("  !chatty     - Set chatty attribute with --")

        elif command == "!clean":
            if hasattr(self, "output"):
                new_state = self.output.toggle_clean_mode()
                status = "ON" if new_state else "OFF"
                color = Fore.GREEN if new_state else Fore.YELLOW
                print(f"{color}Clean mode toggled: {status}{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}[Error] CLIOutput not initialized{Style.RESET_ALL}")

        elif command == "!verbose":
            if hasattr(self, "output"):
                self.output.clean_mode = False
                print(f"{Fore.YELLOW}Verbose mode enabled — all traffic shown.{Style.RESET_ALL}")
            else:
                print(f"{Fore.RED}[Error] CLIOutput not initialized{Style.RESET_ALL}")

        elif command.startswith("!watch "):
            _, target = command.split(" ", 1)
            for agent in self.agents.values():
                agent.agent.watch_agent = target.strip().lower()
            print(f"👁️  Watching only: {target.strip().lower()}")

        elif command == "!unwatch":
            for agent in self.agents.values():
                agent.agent.watch_agent = None
            print("👁️  Watch mode disabled.")

        elif command == "!exit":
                    await self.shutdown()

        elif command == "!debug":
            print("⚙️  Enabling debug logging...")
            logger.setLevel(logging.DEBUG)
            self.output.clean_mode = False
        
        elif command == "!chatty":
            
            parts = line[1:].split()
            if len(parts) < 2:
                return "[CLI] Invalid command."

            cmd, *args = parts

            if len(args) != 2:
                return "[CLI] Usage: !chatty agent_name 0.2"
            agent_name, val_str = args
            try:
                val = float(val_str)
                agent = agents.get(agent_name)
                if agent:
                    agent.chatty_factor = val
                    return f"[CLI] Set {agent_name}.chatty_factor = {val}"
                else:
                    return f"[CLI] Agent '{agent_name}' not found."
            except ValueError:
                return "[CLI] Invalid number."

        else:
            print(f"{Fore.LIGHTRED_EX}Unknown command: {command}. Try !help for options.{Style.RESET_ALL}")

    async def shutdown(self):
        logger.info("Shutting down...")
        try:
            self.memory.close()
            logger.info("Memory saved")
        except Exception as e:
            logger.exception("Error saving memory")
        print("\n[OK] Memory saved. Goodbye.")
        sys.exit(0)

    def shutdown_handler(self, sig, frame):
        asyncio.run(self.shutdown())

    async def receive(self, event):
        target = event.get("target")
        if target == "all":
            for agent in self.agents.values():
                await agent.receive(event)
        elif target in self.agents:
            await self.agents[target].receive(event)
        elif target == "tim":
            print("Tim was message target.")

            return
        else:
            print(f"[Console] No agent found for target: {target}")

    async def human_vote_prompt(self, proposal):
        print(f"\n👨‍⚖️ Council Proposal: {proposal['agent']} wants to respond with message:\n'{proposal['message']}'")
        while True:
            vote = input("Vote [approve / deny / abstain]: ").strip().lower()
            if vote in ["approve", "deny", "abstain"]:
                return vote
            print("Invalid vote. Please type 'approve', 'deny', or 'abstain'.")

    def human_vote_callback(self, proposal):
        print(f"\n👨‍⚖️ Human vote required: {proposal['agent']} wants to say:\n'{proposal['message']}'")
        while True:
            vote = input("Vote [approve/deny/abstain]: ").strip().lower()
            if vote in {"approve", "deny", "abstain"}:
                return vote
            print("Invalid input.")

cli_instance = TimConsoleCLI()
set_cli_instance(cli_instance)
set_shared_bus(cli_instance.bus)


if __name__ == "__main__":
    cli = cli_instance
    asyncio.run(cli.start())
