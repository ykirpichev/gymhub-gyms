# The control loop around an agent

An agent is a loop: the model proposes a tool call, your program runs it, and the result goes back to the model. The model may propose anything, tools fail, and machines restart. This program times out after the money has moved.

```python
class Shop:
    def __init__(self):
        self.charges, self.done = [], {}

    def pay(self, amount, key=None):
        if key in self.done:
            return self.done[key]          # seen before: same answer, no second charge
        self.charges.append(amount)
        receipt = f"receipt {len(self.charges)}"
        if key is not None:
            self.done[key] = receipt
        if len(self.charges) == 1:
            raise TimeoutError("no reply")  # the charge happened, the reply was lost
        return receipt

def retry(call, attempts=3):
    for n in range(attempts):
        try:
            return call()
        except TimeoutError:
            if n == attempts - 1:
                raise

for key in (None, "order-17"):
    shop = Shop()
    if key:
        print(retry(lambda: shop.pay(5, key=key)), shop.charges)
    else:
        print(retry(lambda: shop.pay(5)), shop.charges)
```

The program prints:

```text
receipt 2 [5, 5]
receipt 1 [5]
```

A timeout does not say whether the action happened. Without a key, the retry charged twice. With a key, the service recognized the request. Only the service can do that: the caller never saw the first answer.

#### Before a call

Validate the arguments against the tool's schema: required fields, types, unknown names. Send problems back to the model as data it can correct. Ask for approval before a side effect. In Python, `True` is an `int`, so check booleans first.

#### During a run

- **Order.** Steps with dependencies run in topological order. Find cycles before the first step. Independent steps can run at the same time.
- **Limits.** Cap the steps, the time per tool and the number of concurrent calls. Stop when the same call keeps repeating.
- **Memory.** Keep pinned messages and the newest ones that fit the token budget. A summary of the rest uses the same budget.

#### After a crash

Write each model response to a log before acting on it, and mark a tool as started before it runs. On restart the log shows which calls finished, which never began, and which may have acted.

In the exercises the model is a fixed script, so a run is reproducible. Production agent loops are tested the same way.
