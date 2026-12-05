from collections import OrderedDict


class PrefixCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.entries = OrderedDict()

    def get(self, key):
        if key not in self.entries:
            return -1
        self.entries.move_to_end(key)
        return self.entries[key]

    def put(self, key, tokens):
        if key in self.entries:
            self.used -= self.entries.pop(key)
        if tokens > self.capacity:
            return []
        evicted = []
        while self.used + tokens > self.capacity:
            old, size = self.entries.popitem(last=False)
            self.used -= size
            evicted.append(old)
        self.entries[key] = tokens
        self.used += tokens
        return evicted
