"""
AsyncSharedBus — the central nervous system of ALETHEIA.

All inter-agent communication flows through the bus.
Agents subscribe, publish events, and receive events targeted at them or "all".
"""

import asyncio
import logging
from typing import Protocol, Callable, Optional
from core.types import Event, EventType

log = logging.getLogger("aletheia.bus")


class Subscriber(Protocol):
    """Anything that can receive events."""
    name: str
    async def receive(self, event: Event) -> None: ...


class AsyncSharedBus:
    def __init__(self):
        self._subscribers: dict[str, Subscriber] = {}
        self._queue: asyncio.Queue[Event] = asyncio.Queue()
        self._listeners: list[Callable[[Event], None]] = []
        self._running = False

    def subscribe(self, agent: Subscriber):
        """Register an agent to receive events."""
        self._subscribers[agent.name] = agent
        log.info(f"Subscribed: {agent.name}")

    def unsubscribe(self, name: str):
        """Remove an agent from the bus."""
        self._subscribers.pop(name, None)
        log.info(f"Unsubscribed: {name}")

    def add_listener(self, callback: Callable[[Event], None]):
        """Add a passive listener (e.g., WebSocket bridge, logger).
        Listeners see every event but don't participate as agents."""
        self._listeners.append(callback)

    async def publish(self, event: Event):
        """Put an event on the bus for dispatch."""
        await self._queue.put(event)

    async def run(self):
        """Main dispatch loop. Run as an asyncio task."""
        self._running = True
        log.info("Bus dispatcher started")

        while self._running:
            try:
                event = await self._queue.get()
                log.debug(f"[{event.source} -> {event.target}] {event.type.value}: {event.data[:80]}")

                # Notify all passive listeners (WebSocket bridge, UI, etc.)
                for listener in self._listeners:
                    try:
                        listener(event)
                    except Exception as e:
                        log.error(f"Listener error: {e}")

                # Dispatch to targeted agent(s)
                if event.target == "all":
                    tasks = [
                        asyncio.create_task(self._safe_deliver(sub, event))
                        for name, sub in self._subscribers.items()
                        if name != event.source  # Don't echo back to sender
                    ]
                    if tasks:
                        await asyncio.gather(*tasks)
                else:
                    sub = self._subscribers.get(event.target)
                    if sub:
                        await self._safe_deliver(sub, event)
                    else:
                        log.warning(f"No subscriber '{event.target}' for event from {event.source}")

            except asyncio.CancelledError:
                break
            except Exception as e:
                log.error(f"Bus dispatch error: {type(e).__name__}: {e}")

        log.info("Bus dispatcher stopped")

    async def _safe_deliver(self, subscriber: Subscriber, event: Event):
        """Deliver an event to a subscriber with error isolation."""
        try:
            await subscriber.receive(event)
        except Exception as e:
            log.error(f"Error delivering to {subscriber.name}: {type(e).__name__}: {e}")

    def stop(self):
        """Signal the dispatch loop to stop."""
        self._running = False
