"""Bounded, non-blocking fan-out for local monitoring clients."""

import asyncio
from dataclasses import dataclass, field
from typing import Any


@dataclass(eq=False, slots=True)
class Subscriber:
    queue: asyncio.Queue = field(repr=False)
    dropped_messages: int = 0


class EventHub:
    def __init__(self, queue_size: int = 16) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self.queue_size = queue_size
        self._subscribers: set[Subscriber] = set()
        self._lock = asyncio.Lock()

    async def subscribe(self) -> Subscriber:
        subscriber = Subscriber(asyncio.Queue(maxsize=self.queue_size))
        async with self._lock:
            self._subscribers.add(subscriber)
        return subscriber

    async def unsubscribe(self, subscriber: Subscriber) -> None:
        async with self._lock:
            self._subscribers.discard(subscriber)

    async def publish(self, event_type: str, payload: dict[str, Any]) -> int:
        envelope = {"type": event_type, "version": 1, "payload": payload}
        async with self._lock:
            subscribers = tuple(self._subscribers)
        for subscriber in subscribers:
            if subscriber.queue.full():
                try:
                    subscriber.queue.get_nowait()
                    subscriber.dropped_messages += 1
                except asyncio.QueueEmpty:
                    pass
            try:
                subscriber.queue.put_nowait(envelope)
            except asyncio.QueueFull:
                subscriber.dropped_messages += 1
        return len(subscribers)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

