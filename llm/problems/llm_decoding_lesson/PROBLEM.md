# Lesson: from logits to tokens on a GPU

After the last layer, a model produces a row of logits per sequence over a vocabulary of tens of thousands of tokens.
Turning those into tokens, for a whole batch at once, is this track. So is the loss that trains a model on its own
sampled answers. The ideas are in [inference, decoding and prompting](#/gym/llm-fundamentals/inference_decoding_lesson)
and, for the RL loss, [post-training and reinforcement learning](#/gym/llm-fundamentals/rl_lesson).

##### Why decoding code needs care on a GPU

Decoding logic is full of data-dependent steps: keep the top `k`, keep tokens until the probabilities sum to `p`,
stop at the first rejected draft token. Written with Python `if`s and loops it forces a GPU-to-CPU sync per step and
per sequence. The tensor versions use a few recurring tools:

| need | tool |
|---|---|
| the `k` largest of each row | `torch.topk` |
| a cut-off that depends on a running sum | `sort`, `cumsum`, compare, then `scatter` the mask back to the original order |
| the first position where a condition fails, per row | `cumprod` of the "still accepted" mask, or `argmax` on the failure mask |
| a sample from a categorical distribution with a given uniform number | `cumsum` and `searchsorted` |
| best `W` of `W · V` candidates | flatten, `topk`, then `//` and `%` to recover beam and token |

##### This track

- **`sampling_filter`**: mask logits outside the top-k set and the nucleus (top-p) set with `-inf`, for a whole batch.
  The CPU version, with the draw itself, is ML coding's [`top_k_top_p_sampling`](#/gym/ml-coding/top_k_top_p_sampling).
- **`beam_search_step`**: extend `W` beams by one token for every sequence in the batch and return parents and tokens.
  The full search on a toy model is [beam search over a bigram model](#/gym/llm-fundamentals/beam_search).
- **`speculative_accept`**: verify a batch of draft tokens with the rejection rule that keeps the target model's
  distribution exactly, then resample at the first rejection. The rule itself, one sequence at a time, is
  [speculative decoding: accept or resample](#/gym/llm-fundamentals/speculative_accept); when speculation pays off is
  in [the serving deep dive](#/gym/llm-fundamentals/serving_lesson).
- **`grpo_loss`**: group-relative advantages, the clipped policy ratio, and a KL penalty, averaged over the masked
  completion tokens. The advantage step alone is [`grpo_advantages`](#/gym/llm-fundamentals/grpo_advantages).

> [!NOTE]
> Every exercise gives you the random numbers it needs, so the result is deterministic and can be checked exactly.
