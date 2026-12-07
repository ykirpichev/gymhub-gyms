# Schedule continuous batching without starving anyone

Read `/app/INCIDENT.md`, then make `serving/scheduler.py` in `/app` follow the continuous batching
contract in `/app/README.md`. `Scheduler(total_blocks, block_size, max_batch_tokens, max_running)` plans
each forward pass of an LLM server over a paged KV cache:

1. `add()` queues a request at the back, and refuses duplicates, empty requests and requests that can
   never run (a prompt above `max_batch_tokens`, or more blocks than the cache has);
2. a request holding `L` tokens holds `ceil(L / block_size)` blocks, never fewer;
3. **decode** first: every running request, oldest admission first, generates a token; when the blocks
   run out, preempt the **newest** admission, free its blocks and put it at the **front** of the queue;
4. **prefill** only in a step without preemptions: first come, first served, no skipping ahead, within
   the step's token budget, `max_running` and free blocks (prompt plus its first token);
5. **finish**: requests that reached `max_new_tokens` leave and free their blocks.

`step()` returns the plan (`decode`, `prefill`, `preempted`, `finished`) in the exact order the README
gives. Hidden tests drive thousands of steps of random traffic (steady chat, long RAG prompts, a nearly
full KV cache, requests that must be refused) with fresh random cases each time, and compare every plan
with the contract. They also check that no request waits forever and that blocks are never over-committed.
