# Repair an evaluation report

Two teams evaluated the same checkpoint and got different numbers. The only difference was the batch size. The starter is their evaluation code. It runs, and it gets clean, equal-sized batches roughly right. Fix it.

`solve(batches, num_classes, ignore)` receives a list of batches. Each is a dict with `logits` (`n × C` floats) and `labels` (`n` ints). A label equal to `ignore` marks an example that must not affect any number in the report. Every other label is in `0 .. C-1`.

Return a dict with these values over **all scored examples together**, whatever the batching:

- `loss`: mean cross-entropy, exact even when a target's probability rounds to 0.
- `accuracy`: share of examples whose largest logit is at the label. Equal logits resolve to the lower class.
- `recall`: a list of `C` floats, correct examples of the class over examples **labelled** with it. A class with no labelled example gets 0.
- `macro_f1`: the mean F1 over the classes that appear among the labels or the predictions. A class that appears in neither is left out.

If no example is scored, `loss`, `accuracy` and `macro_f1` are 0 and `recall` is all zeros. Do not modify the inputs.

```
batches = [{"logits": [[2., 0., 0.], [0., 2., 0.], [3., 0., 0.]], "labels": [0, 0, -1]},
           {"logits": [[0., 1., 0.]], "labels": [1]}]
solve(batches, 3, -1)
-> {"loss": 1.0102, "accuracy": 0.6667, "recall": [0.5, 1.0, 0.0], "macro_f1": 0.6667}
```

Before you edit, write down one tiny input per rule above and compare the starter's output with your own count.

**Follow-ups** (answered in the worked solution)

- Evaluation runs on 8 machines. What should each one send?
- Which of these bugs would unit tests on a single batch miss?
