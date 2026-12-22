# Build features without the future

Build training features for a card-fraud model.

- `events` holds `[card, time, amount]` in no particular order.
- `decisions` holds `[card, time]`: the moments at which the model had to decide.
- An event at time `s` reaches the feature store at `s + delay`. A decision at `t` may use an event only if `s + delay ≤ t`.
- The window covers the last `window` seconds before the decision by event time: `s > t − window`.

For each decision return `[count, total, since_last]`: the number and the total amount of the usable events of that card in the window, and `t` minus the time of the **latest usable event of that card, inside the window or not** (`None` if there is none). Times and amounts are integers. There are up to 100,000 events and 100,000 decisions, and one card can own most of them.
