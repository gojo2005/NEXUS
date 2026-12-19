"""Thread-safe first use of shared, expensive resources."""

from functools import lru_cache, wraps
from threading import Lock


def shared_resource(factory):
    """Lock outside the cache so simultaneous misses cannot build two instances."""
    cached = lru_cache(maxsize=1)(factory)
    lock = Lock()

    @wraps(factory)
    def get():
        with lock:
            return cached()

    get.cache_info = cached.cache_info
    get.cache_clear = cached.cache_clear
    return get
