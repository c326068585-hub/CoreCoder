class Cache:
    def __init__(self):
        self._values = {}

    def get(self, key, loader):
        if self._values.get(key):
            return self._values[key]
        value = loader()
        self._values[key] = value
        return value
