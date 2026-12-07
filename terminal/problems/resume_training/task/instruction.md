# Make checkpoint resume exact

Read `/app/RUNBOOK.md`. A training run that is interrupted and resumed from its checkpoint must end
**bit-for-bit identical** to the same run done in one go, however many times it is interrupted and at
whatever step (including in the middle of an epoch).

Fix checkpointing in `/app` (`trainer/core.py`, and `train.py` if you need to). Rules:

- Do not change the training itself: an uninterrupted run must print exactly the weights it prints
  today, for any config of the same shape as `config.json`.
- Keep `train.py`'s command line and its JSON output. The checkpoint must be a JSON file; what goes in
  it is up to you. Use only the Python standard library.

Hidden tests train with fresh configs, interrupt runs at random steps (sometimes several times), and
compare the final weights exactly.
