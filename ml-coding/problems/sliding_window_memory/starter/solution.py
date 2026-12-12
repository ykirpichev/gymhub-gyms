from typing import Callable, TypedDict


class Message(TypedDict):
    pinned: bool


class SlidingWindowMemory:
    """Fit a conversation into a token budget, pinning system messages and summarizing the rest."""

    def __init__(
        self,
        count_tokens: Callable[[Message], int],
        summarize: Callable[[list[Message]], Message],
        budget: int,
    ) -> None:
        raise NotImplementedError

    def build(self, messages: list[Message]) -> list[Message]:
        """Return pinned messages, an optional summary, and the newest messages that fit."""
        raise NotImplementedError
