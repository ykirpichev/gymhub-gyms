# Lesson: streaming and sketches

Logs, token streams and corpora are often too large to store or to read twice. A **sketch** is a small summary built
in one pass that answers one kind of question **approximately**, with an error you choose by choosing its size. Most
sketches are built from hashes: a good hash makes arbitrary data look like uniform random numbers, and the analysis
is then about random numbers.

## One fixed hash

Every exercise in this track uses the same 64-bit hash, `mix64` (the finaliser of splitmix64), so that your answer
is exactly reproducible in Python, C++ and Rust. Arithmetic is modulo 2⁶⁴: in Python mask with `(1 << 64) − 1`; in
C++ use `uint64_t`; in Rust use `u64` with `wrapping_add` and `wrapping_mul`. Production code would pick a seeded
hash (xxHash, MurmurHash3) and a random seed per run.

## The questions and the sketches

| Question                                   | Sketch                    | Memory              | Error                                  |
| ------------------------------------------ | ------------------------- | ------------------- | -------------------------------------- |
| a uniform sample of `k` items              | reservoir sampling        | `k` items           | exact distribution                     |
| have I seen `x`?                           | Bloom filter              | ≈ 10 bits per item  | false positives ≈ 1 %, no false negatives |
| which items are frequent?                  | Misra–Gries               | `k` counters        | each count low by ≤ `n/(k+1)`          |
| how often did `x` occur?                   | count-min                 | `d × w` counters    | high by ≤ `e·n/w` w.p. `1 − e^(−d)`     |
| how many distinct items?                   | HyperLogLog               | `m` 6-bit registers | ≈ `1.04/√m` relative                   |
| which node owns key `x`, as nodes change?  | consistent hashing        | `v` points per node | moves ≈ `1/n` of keys per change       |
| which pairs of sets are similar?           | MinHash + LSH             | `k` hashes per set  | agreement rate estimates Jaccard       |

## Three patterns behind them

**One-sided error.** A Bloom filter never misses an item it has seen; count-min never underestimates; Misra–Gries
never overestimates. Knowing the direction of the error tells you how to use the answer: a Bloom "no" is certain, a
count-min estimate is an upper bound.

**Minimum or maximum of hashes.** The smallest hash of a set (MinHash) or the longest run of leading zeros
(HyperLogLog) is a statistic that duplicates cannot change and that two sketches can combine by taking a min or max,
so sketches of shards **merge**.

**Splitting into buckets.** One estimate is noisy. Count-min takes the minimum of `d` rows, HyperLogLog averages `m`
registers with a harmonic mean, LSH ORs together `b` bands of `r` ANDed hashes. More buckets, less variance, more
memory: the dial is explicit.

```mermaid
flowchart LR
  S["stream"] --> H["hash each item"]
  H --> B["bucket by some bits"]
  B --> U["update a tiny state: bit, counter, max, min"]
  U --> Q["query: combine buckets"]
  U -. "merge with another shard" .-> U
```

## In ML systems

Deduplicating pretraining corpora (MinHash + LSH, Bloom filters for exact URL dedup), counting distinct users or
prompts per day (HyperLogLog in the analytics store), hot prompt prefixes and tokens (heavy hitters, count-min),
routing requests to KV-cache shards so that scaling the fleet keeps most caches warm (consistent hashing), and
uniform samples of traffic for evaluation sets (reservoir sampling).

## Exercises in this track

[A fixed-size sample of an endless log](#/gym/algo/reservoir_shard_sample),
[Skip URLs the crawler has already fetched](#/gym/algo/bloom_seen_urls),
[The most frequent tokens in one pass](#/gym/algo/heavy_hitters_misra_gries),
[Approximate token counts in fixed memory](#/gym/algo/count_min_tokens),
[Distinct users per day in 16 KB](#/gym/algo/hll_distinct_users),
[Route cache keys to shards as nodes come and go](#/gym/algo/consistent_hash_ring) and
[Near-duplicate documents in a training corpus](#/gym/algo/minhash_near_duplicates). The exercises are our own; the
references below are for the theory.

## Further reading

- Graham Cormode, [Sketch Techniques for Approximate Query Processing](https://dimacs.rutgers.edu/~graham/pubs/papers/sk.pdf), and
  Cormode and Muthukrishnan, [An improved data stream summary: the count-min sketch](https://doi.org/10.1016/j.jalgor.2003.12.001), 2005.
- Flajolet, Fusy, Gandouet and Meunier, [HyperLogLog: the analysis of a near-optimal cardinality estimation algorithm](https://algo.inria.fr/flajolet/Publications/FlFuGaMe07.pdf), 2007;
  Heule, Nunkesser and Hall, [HyperLogLog in practice](https://research.google/pubs/hyperloglog-in-practice-algorithmic-engineering-of-a-state-of-the-art-cardinality-estimation-algorithm/), 2013.
- Bloom, [Space/time trade-offs in hash coding with allowable errors](https://doi.org/10.1145/362686.362692), 1970;
  Kirsch and Mitzenmacher, [Less hashing, same performance](https://doi.org/10.1002/rsa.20208), 2008.
- Misra and Gries, [Finding repeated elements](https://doi.org/10.1016/0167-6423(82)90012-0), 1982; Vitter,
  [Random sampling with a reservoir](https://doi.org/10.1145/3147.3165), 1985.
- Karger et al., [Consistent hashing and random trees](https://doi.org/10.1145/258533.258660), 1997.
- Leskovec, Rajaraman and Ullman, *Mining of Massive Datasets*, chapters 3–4 (MinHash, LSH, streams):
  [mmds.org](http://www.mmds.org/); Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499).
