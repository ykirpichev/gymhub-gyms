"""Server-sent events parser for streamed completions.

    parser = SSEParser()
    for chunk in response.iter_bytes():      # chunks are split wherever the network felt like it
        for event in parser.feed(chunk):
            handle(event)                    # {"event": "message", "data": "...", "id": None}
    parser.close()
"""


class SSEParser:
    def __init__(self):
        self._data = []
        self._event = None
        self._id = None

    def feed(self, chunk: bytes) -> list:
        events = []
        text = chunk.decode("utf-8", errors="replace")
        for line in text.split("\n"):
            if line == "":
                if self._data:
                    events.append({"event": self._event or "message", "data": "\n".join(self._data), "id": self._id})
                self._data, self._event = [], None
                continue
            field, _, value = line.partition(":")
            value = value.lstrip()
            if field == "data":
                self._data.append(value)
            elif field == "event":
                self._event = value
            elif field == "id":
                self._id = value
        return events

    def close(self) -> list:
        return []
