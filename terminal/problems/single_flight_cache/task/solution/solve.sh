#!/bin/bash
set -e
cat > /app/weights/cache.py <<'PY'
"""Process-wide cache in front of slow loads, with single-flight loading per key."""
import threading


class _Flight:
    def __init__(self):
        self.done = threading.Event()
        self.value = None
        self.error = None


class LoadingCache:
    def __init__(self, loader):
        self._loader = loader
        self._values = {}
        self._flights = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._values:
                return self._values[key]
            flight = self._flights.get(key)
            leader = flight is None
            if leader:
                flight = self._flights[key] = _Flight()
        if not leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value
        try:
            value = self._loader(key)
        except BaseException as exc:
            with self._lock:
                del self._flights[key]
            flight.error = exc
            flight.done.set()
            raise
        with self._lock:
            self._values[key] = value
            del self._flights[key]
        flight.value = value
        flight.done.set()
        return value
PY
