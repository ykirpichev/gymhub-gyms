# How we score the QA eval

Inputs are JSON Lines files.

- `train.jsonl`: `{"prompt": str, "answer": str}`, the fine-tuning data.
- `test.jsonl`: `{"id": str, "prompt": str, "answer": str}`. If an `id` appears more than once, only
  its first row counts.
- `preds.jsonl`: `{"id": str, "output": str}`, or `{"id": str, "error": str}` when the model server
  failed. Ids may repeat (retries); only the **first** prediction for an id counts, whatever it is.

**Normalization** of a prompt, answer or output: strip leading and trailing whitespace, lowercase,
collapse every run of whitespace to one space, then drop trailing periods.

**Contamination.** A test item whose normalized prompt equals the normalized prompt of any training
row is excluded: it is not scored at all.

**Scoring.** Every other test item is scored. It is correct only when its first prediction has an
`output` whose normalization equals the normalized answer. A missing prediction, or a first
prediction with an `error`, counts as wrong.

**Output**, exactly four lines:

```
scored <number of scored items>
excluded_contaminated <number of test items excluded>
correct <number of correct items>
accuracy <correct / scored, 4 decimals; 0.0000 when nothing is scored>
```
