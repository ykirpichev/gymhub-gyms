class StreamingDetokenizer:
    stopped: bool

    def __init__(self, vocab: list[bytes], stop: list[str]) -> None:
        raise NotImplementedError

    def push(self, token_id: int) -> str:
        """Feed one token and return the text that is now safe to show."""
        raise NotImplementedError

    def finish(self) -> str:
        """End the stream and return the text still held back."""
        raise NotImplementedError
