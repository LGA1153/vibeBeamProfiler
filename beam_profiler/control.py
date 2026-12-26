"""Exclusive application control, serialized on the server event loop."""

from dataclasses import dataclass
import logging


class ControlLost(PermissionError):
    """A request was submitted with an expired page lease."""


@dataclass(frozen=True, eq=False)
class Lease:
    client_id: str


class Control:
    """Each acquisition issues a fresh capability, including A to B to A."""

    def __init__(self):
        self.owner: Lease | None = None

    def enter(self, client_id: str) -> Lease | None:
        if self.owner is None:
            return self.take_over(client_id)
        return self.owner if self.owner.client_id == client_id else None

    def take_over(self, client_id: str) -> Lease:
        logging.getLogger(__name__).info(
            'Browser control transferred' if self.owner else 'Browser connected')
        self.owner = Lease(client_id)
        return self.owner

    def release(self, lease: Lease | None) -> None:
        if self.owner is not None and self.owner is lease:
            self.owner = None
            logging.getLogger(__name__).info('Browser disconnected')

    def check(self, lease: Lease) -> None:
        if lease is None or lease is not self.owner:
            raise ControlLost('This page no longer controls the profiler.')
