## Hint 1
First turn the log into three facts: the history, the last model response, and whether that response has been started and has a result. Then the loop has one decision to make.

## Hint 2
There are four situations: no model response is open (ask the model), a final response (return), a tool response not yet started (run it), and a tool response started without a result (idempotent or not).

## Hint 3
Keep your own `history` list and extend it whenever you append a `"model"` or `"result"` event. Catch `Exception` around the tool, never `BaseException`.
