#!/bin/bash
# Wrong: the reverted fix from INCIDENT.md, one lock around everything.
cat > /app/weights/cache.py <<'PY'
import threading


class LoadingCache:
    def __init__(self, loader):
        self._loader = loader
        self._values = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key not in self._values:
                self._values[key] = self._loader(key)
            return self._values[key]
PY
