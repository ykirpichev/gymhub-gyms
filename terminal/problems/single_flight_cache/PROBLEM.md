# Stop the cache stampede

Read `/app/INCIDENT.md`, then fix `weights/cache.py` in `/app`. `LoadingCache(loader).get(key)` must:

1. call `loader(key)` **at most once at a time per key**: threads that ask for a key while it is being
   loaded wait for that load and get the very same object it returns;
2. let loads of **different keys run in parallel**, and return an already loaded key at once, even while
   other keys are loading;
3. when `loader` raises, raise that same exception in the caller and in every thread that was waiting
   for that load, and **not cache the failure**: the next `get` of the key calls `loader` again;
4. keep a loaded value (even `None`) for the life of the cache;
5. allow a loader to call `get()` for another key (an adapter that needs its base model).

Keep the class name and `get(key)`. Use only the standard library. Hidden tests start many threads
against a slow loader and time them.
