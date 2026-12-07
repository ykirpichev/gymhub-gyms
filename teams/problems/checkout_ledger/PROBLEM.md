# Make the books balance (team task)

Read `/app/TEAM.md`. A small shop's checkout in `/app/shop` is wrong for four independent reasons, one
per module: money handling (`money.py`), pricing against finance's policy (`pricing.py` and
`/app/POLICY.md`), charging and refunding through a flaky payment gateway (`payments.py`) and the
double-entry ledger (`ledger.py`). Each module's docstring is its contract; `checkout.py` and
`gateway.py` are shared and are not where the bugs are.

Fix all four so that `python3 /app/loadtest.py` reports "Books balance". Hidden checks score each part on
its own (0.2 each) and replay other days through the verifier's own checkout and a differently flaky
gateway (0.2). Use only the standard library.
