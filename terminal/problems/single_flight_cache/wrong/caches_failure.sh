#!/bin/bash
# Wrong: single flight per key, but a failed load stays failed forever.
cat > /app/weights/cache.py <<'PY'
from concurrent.futures import Future
import threading


class LoadingCache:
    def __init__(self, loader):
        self._loader = loader
        self._futures = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            fut = self._futures.get(key)
            leader = fut is None
            if leader:
                fut = self._futures[key] = Future()
        if leader:
            try:
                fut.set_result(self._loader(key))
            except BaseException as exc:
                fut.set_exception(exc)
        return fut.result()
PY
