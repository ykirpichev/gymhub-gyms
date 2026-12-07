# Make the eval honest

The team's QA eval in `/app` scores the new fine-tune with:

```
cd /app && python3 eval.py --train data/train.jsonl --test data/test.jsonl --preds data/preds.jsonl
```

Nobody trusts the number it prints. `/app/EVAL.md` is the scoring rule the team agreed on; `eval.py` does not follow
it. Fix `eval.py` so that it implements `EVAL.md` exactly, for any input files, with the same command
line and the four-line output it describes. Use only the Python standard library.

Hidden tests run `python3 /app/eval.py` on fresh train, test and prediction files and compare its
output line by line.
