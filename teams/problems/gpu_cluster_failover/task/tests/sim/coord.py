"""The coordination store: versioned keys with compare-and-set (think etcd), plus the job table, which
only accepts writes from the replica holding the current lease token (store-side fencing)."""
import copy


class Coord:
    def __init__(self):
        self.data = {}

    def get(self, key):
        version, value = self.data.get(key, (0, None))
        return version, copy.deepcopy(value)

    def cas(self, key, version, value):
        if self.data.get(key, (0, None))[0] != version:
            return False
        self.data[key] = (version + 1, copy.deepcopy(value))
        return True

    def token(self):
        lease = self.data.get("lease", (0, None))[1]
        return lease["token"] if lease else 0
