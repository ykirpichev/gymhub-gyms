# Project: a miniature inference server

Wrap your NumPy GPT (or any small open model through a framework of your choice) in a toy serving engine and measure
what each technique buys.

#### First checkpoint

Start with one prompt. Compare the next-token logits with and without the cache, then replay the same requests in different batch orders. Verify that one request never reads another request’s cache.

#### What to bring to the review

Show the same request trace under two scheduling policies. Report throughput, median and p95 latency, and identify which request waited longest and why.

Use the checklist to record the work you verified yourself. Keep the code, input seed and measurements together so a reviewer can reproduce your results.
