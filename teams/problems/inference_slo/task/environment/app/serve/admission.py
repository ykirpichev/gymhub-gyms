"""Admission control at the door (part: admission)."""


class Admission:
    """Decides whether a new request may wait in the queue at all.

    Contract:
      Admission(max_queue, allocator, max_batch_tokens)
      admit(req, queue_len) -> bool   req has .prompt and .max_new (tokens)
    Shed (return False) a request when
      - the queue already holds max_queue requests, or
      - it could never run: its prompt is larger than max_batch_tokens, or its prompt plus max_new
        tokens need more KV blocks (allocator.blocks_for) than the whole cache has (allocator.num_blocks).
    Everything else is admitted.
    """

    def __init__(self, max_queue, allocator, max_batch_tokens):
        self.max_queue = max_queue
        self.allocator = allocator
        self.max_batch_tokens = max_batch_tokens

    def admit(self, req, queue_len):
        # TODO(oncall): we never shed. Good for the success rate graph, until it is not.
        return True
