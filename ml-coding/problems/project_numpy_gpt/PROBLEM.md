# Project: a GPT in NumPy, trained on your own autograd

Build and train a character-level GPT using only NumPy, on a text of about a megabyte (a public-domain book works).

#### First checkpoint

Start with a repeated eight-character string and a tiny vocabulary. Compare your logits with the reference GPT before training. Keep a separate validation passage that no training window overlaps.

#### What to bring to the review

Show a loss curve, the failing gradient check you fixed and two samples from identical prompts. Explain what changed when you varied temperature.

Use the checklist to record the work you verified yourself. Keep the code, input seed and measurements together so a reviewer can reproduce your results.
