def solve(prompts, block_size):
    seen = set()
    hits = misses = 0
    for prompt in prompts:
        for end in range(block_size, len(prompt) + 1, block_size):
            key = tuple(prompt[:end])
            if key in seen:
                hits += 1
            else:
                misses += 1
                seen.add(key)
    return [hits, misses]
