"""A small object store that can die mid-operation (shared; the hidden check has its own copy).

put(path, data) writes a whole object (it replaces any old one), get(path) reads it (FileNotFoundError if
missing), exists(path), list(prefix) returns the paths that start with prefix, sorted, and delete(path)
removes one (missing is fine). When the process "dies" (Crash), the operation in flight does not finish:
a put that dies leaves the first half of its bytes behind (a torn write), anything else does nothing."""


class Crash(Exception):
    """The process died here."""


class FS:
    def __init__(self, crash_at=None):
        self.objects = {}
        self.ops = 0
        self.crash_at = crash_at

    def _op(self):
        self.ops += 1
        return self.crash_at is not None and self.ops == self.crash_at

    def put(self, path, data):
        data = bytes(data)
        if self._op():
            self.objects[path] = data[:len(data) // 2]
            raise Crash(f"died writing {path}")
        self.objects[path] = data

    def get(self, path):
        if self._op():
            raise Crash(f"died reading {path}")
        if path not in self.objects:
            raise FileNotFoundError(path)
        return self.objects[path]

    def exists(self, path):
        if self._op():
            raise Crash(f"died checking {path}")
        return path in self.objects

    def list(self, prefix=""):
        if self._op():
            raise Crash(f"died listing {prefix}")
        return sorted(p for p in self.objects if p.startswith(prefix))

    def delete(self, path):
        if self._op():
            raise Crash(f"died deleting {path}")
        self.objects.pop(path, None)

    def restart(self, crash_at=None):
        """The next process: same objects, a fresh operation counter."""
        self.ops, self.crash_at = 0, crash_at
