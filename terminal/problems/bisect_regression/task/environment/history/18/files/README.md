# textkit

Small text utilities for cleaning training corpora.

```
python3 -m textkit dedupe < corpus.txt > clean.txt
```

Run `python3 bench.py` before and after changing `dedupe` or `normalize`: a corpus shard has
millions of lines, so dedupe must stay linear.
