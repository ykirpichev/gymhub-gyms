# Cache the prompt, keep the answers (team task)

Read `/app/TEAM.md` and `/app/POLICY.md`. An LLM serving engine in `/app` (toy models, real mechanics)
serves requests that share system prompts, sample two answers at once and decode speculatively. It is
wrong for five independent reasons, one per module in `/app/serve`: the KV block pool (`blocks.py`), the
prefix cache (`prefix.py`), speculative acceptance (`spec.py`), the streaming detokenizer (`stream.py`)
and the scheduler, which must follow `POLICY.md` (`scheduler.py`). Each module's docstring is its
contract; `sim/` and `checks.py` are shared and are not where the bugs are.

Fix all five so that `python3 /app/check.py` passes. Hidden checks score each part on its own (0.15
each) and then replay the whole engine on other seeds and KV-cache sizes, where every request's text and
finishing step must match the reference and no block may leak (0.25). Use only the standard library.
