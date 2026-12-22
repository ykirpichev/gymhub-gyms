## Hint 1
Write one coroutine that runs a single tool and always returns a result dict, whatever the tool does. `asyncio.wait_for(tools[name](**args), timeout)` raises `TimeoutError`. So can the tool itself: how will you tell the two apart?

## Hint 2
A loop is easier to control than a semaphore here. Repeat: mark calls to skip, start ready calls while there is room, then `await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)`.

## Hint 3
Put the loop in `try` / `finally`. In `finally`, cancel the tasks that are still running, then `await asyncio.gather(*tasks, return_exceptions=True)` so their cleanup finishes before you return.
