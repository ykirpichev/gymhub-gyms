# serving: the continuous batching contract

`Scheduler(total_blocks, block_size, max_batch_tokens, max_running)` plans each forward pass of an LLM
server. The KV cache has `total_blocks` blocks of `block_size` tokens. A request holding `L` tokens
(prompt plus generated) holds `ceil(L / block_size)` blocks. `max_running <= max_batch_tokens`.

`add(req_id, prompt_len, max_new_tokens)` queues a request at the back of the waiting queue. It raises
`ValueError` for a duplicate id, a length below 1, or a request that can never run: a prompt longer than
`max_batch_tokens`, or `ceil((prompt_len + max_new_tokens) / block_size) > total_blocks`.

`step()` returns `{"decode": [...], "prefill": [...], "preempted": [...], "finished": [...]}` (request
ids) and works in three phases:

1. **Decode.** Every running request, oldest admission first, generates one token: it costs 1 token of
   the step's `max_batch_tokens` and may need one more block. While there are not enough free blocks for
   it, preempt the running request admitted most recently (it may be this one): free all its blocks,
   forget its generated tokens (it will be recomputed) and put it at the **front** of the waiting queue.
   Preempted requests are listed in `preempted` in the order they were preempted. A request that was
   preempted is not in `decode`. Once the current request itself is preempted, the decode phase ends.
2. **Prefill.** Only in a step without preemptions. Admit waiting requests from the front of the queue,
   first come, first served: while fewer than `max_running` are running, the front request is admitted
   when its prompt fits the tokens left in the step and `ceil((prompt_len + 1) / block_size)` blocks are
   free (its prompt and its first generated token). Stop at the first request that does not fit: never
   skip it for a later one. An admitted request is the newest admission.
3. **Finish.** Each decoded or prefilled request has one more generated token. Requests that reached
   `max_new_tokens` leave (their blocks are freed) and are listed in `finished`, oldest admission first.

Lists `decode` and `prefill` are in the order the phases visited the requests. A preempted request that
is admitted again counts as a new admission and prefills its whole prompt again.
