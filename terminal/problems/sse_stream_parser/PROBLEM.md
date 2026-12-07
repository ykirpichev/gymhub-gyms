# Fix the token stream parser

Users of the chat app report garbled replies: emoji turn into `�`, words go missing, and
indented code loses its indentation. It only happens in production, where completions are streamed
over real networks; the unit test in `/app` passes.

The client parses the stream with `llmclient.SSEParser` (`/app/llmclient/sse.py`). Make it follow the
format in `/app/STREAMING.md` exactly, **however the byte stream is split into chunks**. Keep the class,
`feed(chunk: bytes) -> list` and `close() -> list`, and the event dict shape. Standard library only.

Hidden tests replay many streams, split into chunks at random byte offsets, and compare every event.
