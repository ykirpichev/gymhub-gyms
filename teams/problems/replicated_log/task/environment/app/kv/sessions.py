"""Exactly-once client operations (part: sessions)."""


class Sessions:
    """Clients number their operations 1, 2, 3, ... and retry an operation, with the same number, until
    it is acknowledged; so the log can hold the same (client, seq) more than once, and an old retry can
    even land after a newer operation of the same client.

    apply(client, seq, op, store) is called for every committed entry, in log order, on every node:
      - seq greater than the client's last applied seq: run op on store, remember its reply, return it;
      - seq equal to the client's last applied seq: do not run it again; return the remembered reply;
      - seq lower than that: an old duplicate; do nothing, return None.
    op is ["append", key, value]: append value to the list store[key]; the reply is the list's new length.
    """

    def __init__(self):
        self._replies = {}

    def apply(self, client, seq, op, store):
        if seq in self._replies:
            return self._replies[seq]
        reply = run(op, store)
        self._replies[seq] = reply
        return reply


def run(op, store):
    kind, key, value = op
    assert kind == "append", kind
    store.setdefault(key, []).append(value)
    return len(store[key])
