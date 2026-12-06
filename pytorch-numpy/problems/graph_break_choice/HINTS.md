## Hint 1

Dynamo can run any Python that depends only on things it knows at trace time (shapes, flags, constants). It must stop when the Python needs a value that only exists once the kernels have run.
