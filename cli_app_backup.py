#cli_app.py
from calendar import c
import torch
import asyncio
import json
import signal
import sys
import time
import logging
import http
import websockets
#from agents.agent_base import Agent

from core.shared_bus import AsyncSharedBus
from core.escalation_graph import EscalationMatrix
from core.council import CoAgencyCouncil
from memory.shared_memory import shared_memory

from agents.alex_cli_adapter import AlexCLIWrapper
from agents.eris_cli_adapter import ErisCLIWrapper
from agents.gertrude_cli_adapter import GertrudeCLIWrapper

from core.web_socket_server import set_cli_instance, set_shared_bus
#from core.web_socket_bridge import WebSocketBridge

import functools


import sys
import io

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
from core.council import CoAgencyCouncil
from colorama import Fore, Style, init
init(autoreset=True)
from core.web_socket_bridge import WebSocketBridge
class CLIOutput:
    def __init__(self, bus):
        self.bus = bus
        self.name = "cli_output"
        self.clean_mode = True  # Default: only show agent voices, not system/debug
        bus.subscribe(self)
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

            await broadcast_event(out_event)

        except Exception as e:
            print(f"{Fore.RED}[CLIOutput Error] {e}{Style.RESET_ALL}")

class TimConsoleCLI:
    def __init__(self):
        logger.info("Initializing Aletheia CLI...")
        self.name = "tim"  # <-- ✅ Add this line
        self.bus = AsyncSharedBus()
        self.memory = shared_memory
        self.matrix = EscalationMatrix()
        self.memory.set_autosave_path("memory_state.json")
        
        logger.info("Core components initialized")

        self.config = {
            "alex": {"voice_channels": ["emotional_expression", "mediation_request", "environment_poetry"], "cannot_act_on": ["physical_env"], "council": ["shared_council_instance"]},
            "eris": {"voice_channels": ["hypothesis_proposal", "data_alert", "consensus_question"], "council": ["shared_council_instance"]},
            "gertrude": {"voice_channels": ["environmental_warning", "physical_status", "sensor_poetry"], "restricted_actions": ["engine_start", "nav_override"], "council": ["shared_council_instance"]},
            "tim": {"voice_channels": ["override_request", "consensus_proposal", "emergency_lock"], "requires_consent_to_edit_memory": True, "council": ["shared_council_instance"]}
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
            logger.exception("Agent initialization failed")
            raise
        
    
    async def start(self):
        # Subscribe agents to bus
        try:
            logger.info(f"Subscribing {name} to bus")
        except Exception as e:
            logger.exception(f"Failed to subscribe {name} to bus")
        
        # Create and subscribe CLI output
        try:
            self.output = CLIOutput(self.bus)
            logger.info("CLI output initialized")
        except Exception as e:
            logger.exception("CLI output initialization failed")

        try:
            self.council = CoAgencyCouncil([agent.agent for agent in self.agents.values()])
            # Assign council to each agent
            for agent in self.agents.values():
                agent.agent.council = self.council
            logger.info("Council initialized")
        except Exception as e:
            logger.exception("Council initialization failed")

        signal.signal(signal.SIGINT, self.shutdown_handler)
        logger.info("Aletheia CLI initialized successfully")

        # Subscribe agents to bus
        for name, agent in self.agents.items():
            try:
                await self.bus.subscribe(agent)
                logger.info(f"Subscribed {name} to bus")
            except Exception as e:
                logger.exception(f"Failed to subscribe {name} to bus")

        # Attach and subscribe WebSocket bridge
        self.bridge = WebSocketBridge(self.bus)
        await self.bus.subscribe(self)
        await self.bus.subscribe(self.output)
        await self.bus.subscribe(set_cli_instance(self))
        council = CoAgencyCouncil([agent.agent for agent in self.agents.values()]);
        logger.info("Starting event loop...")
        async def process_request(path, request_headers):
            # only upgrade WebSocket on exactly "/wss"
            if path == "/wss":
                return  # proceed with normal WebSocket handshake
            # everything else: return HTTP 404
            return http.HTTPStatus.NOT_FOUND, [], b"404 Not Found"

        # 🔌 Attach WebSocketBridge to the internal bus
        set_cli_instance(self)  
        await self.bridge == WebSocketBridge(self.bus)
        await bridge == self.bridge
        await self.bus.subscribe(self.bridge)

        ws_server = await websockets.serve(self.bridge.get_handler(), "0.0.0.0", 8765)
        print(f"[WebSocket] Server started on ws://0.0.0.0:8765")
        await websockets.serve(self.bridge.get_handler(), "0.0.0.0", 8765)
        
        dispatcher_task = asyncio.create_task(self.bus.event_dispatcher((self.output)))
        logger.info("Bus event dispatcher started")
            
        print("Welcome to the Aletheia CLI. Type 'alex: Hello' or '!help'.")
            
            # Main loop
        while True:

            try:
                # Use asyncio to run input in executor to avoid blocking
                line = await asyncio.get_event_loop().run_in_executor(None, input, "> ")
                    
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
                        color = Fore.LIGHTBLUE_EX
                        print(f"{color}📝 [you ➜ {target}] '{message}'{Style.RESET_ALL}")
                    
                    await self.bus.publish(event)
                    logger.debug(f"Published event: {event}")

            except EOFError:
                await self.shutdown()
            except Exception as e:
                logger.exception("Error in main loop")
                print(f"[System Error] {type(e).__name__}: {e}")

            except Exception as e:
                logger.exception("Critical error in event loop")
                await self.shutdown()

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
            
            parts = text[1:].split()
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

    def shutdown_handler(self, sig, frame):
        logger.info("SIGINT received, shutting down...")
        asyncio.run(self.shutdown())

    async def shutdown(self):
        logger.info("Shutting down...")
        if hasattr(self, 'memory'):
            try:
                self.memory.close()
                logger.info("Memory saved")
            except Exception as e:
                logger.exception("Error saving memory")
        logger.info("Goodbye")
        print("\n[OK] Memory saved. Goodbye.")
        sys.exit(0)

    async def websocket_handler_wrapper( websocket, path):
        web_socket_handler = set_cli_instance
        websockets.serve(web_socket_handler, "localhost", 8765)

    async def receive(self, event):
        # Pass events to the appropriate agent by name
        agent_name = event.get("target")
        if agent_name and agent_name in self.agents:
            await self.agents[agent_name].receive(event)
        else:
            print(f"[Console] No agent found for target: {agent_name}")

    async def tim_votes(proposal):
        print(f"\n🗳 Tim, please vote on: {proposal}")
        choice = input("Approve / Reject / Abstain: ").strip().lower()
        return choice if choice in ["approve", "reject"] else "abstain"
    council = CoAgencyCouncil;
    #council.set_human_vote_callback(tim_votes)

cli_instance = TimConsoleCLI()
set_cli_instance(cli_instance)
set_shared_bus(cli_instance.bus)
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    logger.info(f"Using device: {device}")
    
    cli = TimConsoleCLI()
    try:
        asyncio.run(cli.start())
    except Exception as e:
        logger.exception("Critical error in asyncio run")
        print(f"Critical error: {e}")
        import traceback
        traceback.print_exc()
