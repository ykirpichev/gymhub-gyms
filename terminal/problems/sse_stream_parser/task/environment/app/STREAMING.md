# The event stream format we parse

The completion server streams UTF-8 text in the server-sent events format. `SSEParser.feed(chunk)`
receives raw bytes, split at arbitrary places (inside a line, inside a line ending, inside a multi-byte
character), and returns the events completed by that chunk, in order. `close()` is called once at end
of stream and returns what is left to dispatch (see rule 7).

1. A UTF-8 byte order mark at the very start of the stream is ignored.
2. Lines end with `\r\n`, `\n` or `\r`. A `\r\n` pair is **one** line ending even when a chunk
   boundary falls between the `\r` and the `\n`.
3. A line starting with `:` is a comment: ignored.
4. Otherwise the line is `field:value`, split at the first `:`; if the value then starts with a
   space, exactly **one** space is removed. A line without `:` is a field with an empty value.
5. Fields: `data` appends the value to the event's data lines; `event` sets the event type; `id` sets the
   last event id, which **persists** for later events until changed (an `id` value containing a NUL
   character is ignored). Any other field is ignored.
6. An empty line dispatches the event: `{"event": type or "message", "data": data lines joined with
   "\n", "id": last event id or None}`, then clears the data lines and the type. An event with no
   data lines is not dispatched (its type is still cleared).
7. At end of stream, an event that was not terminated by an empty line is discarded: `close()`
   returns `[]`. A final line with no line ending is discarded with it.
