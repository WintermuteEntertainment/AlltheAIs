# AlltheAIs

Multi-agent AI system with co-agency architecture. Features multiple specialized agents (Alex, Eris, Gertrude) that communicate via a shared async bus, with escalation matrices, council-based consensus, and shared memory.

## Architecture

- **Agents**: Alex (emotional/mediation), Eris (hypothesis/data), Gertrude (environmental/sensor), Tim (override/consensus)
- **Core**: Shared async bus, escalation graph, co-agency council, shared memory
- **Interface**: CLI app with WebSocket bridge for real-time communication
- **Models**: Local LLM inference via llama.cpp

## Components

- `main.py` — Entry point, agent initialization and bus setup
- `cli_app.py` — CLI interface with WebSocket server
- `agents/` — Agent adapters and base classes
- `core/` — Shared bus, escalation matrix, council logic
- `memory/` — Shared memory system
- `tim_interface.py` — Tim's console interface
