# Design an LLM serving deployment

Design a serving system for a 70B-parameter chat model. Users expect the first token in under a second and then at least 20 tokens per second. Traffic peaks at 200 concurrent conversations with up to 8K tokens of context. Use GPUs with 80 GB of memory each. Explain your design.

Answer as you would out loud, with rough numbers.
