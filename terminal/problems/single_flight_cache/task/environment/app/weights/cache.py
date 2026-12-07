"""Process-wide cache in front of slow loads (model weights, tokenizers, adapters).

    cache = LoadingCache(load_adapter)
    adapter = cache.get("support-bot-v3")   # loads once, then served from memory
"""


class LoadingCache:
    def __init__(self, loader):
        self._loader = loader
        self._values = {}

    def get(self, key):
        if key in self._values:
            return self._values[key]
        value = self._loader(key)
        self._values[key] = value
        return value
