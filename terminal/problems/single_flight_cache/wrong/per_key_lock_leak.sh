#!/bin/bash
# Wrong: per-key locks, but the lock table itself is unguarded, so two threads can make two locks.
cat > /app/weights/cache.py <<'PY'
import threading
import time


class LoadingCache:
    def __init__(self, loader):
        self._loader = loader
        self._values = {}
        self._locks = {}

    def get(self, key):
        if key in self._values:
            return self._values[key]
        if key not in self._locks:
            time.sleep(0.001)
            self._locks[key] = threading.Lock()
        with self._locks[key]:
            if key not in self._values:
                self._values[key] = self._loader(key)
            return self._values[key]
PY
