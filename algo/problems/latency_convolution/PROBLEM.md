# The latency histogram of a two-stage pipeline

**Level:** hard   **Teaches:** convolution, the fast Fourier transform, the number-theoretic transform, roots of unity modulo a prime

## Task

A request passes through two independent stages. `a[i]` counts sampled requests whose first stage took `i` ms, and
`b[j]` those whose second stage took `j` ms. Pairing every sample of one stage with every sample of the other, the
number of pairs with total latency `k` is `c[k] = Σ a[i] · b[k − i]`. Return `c` for `k = 0 .. len(a) + len(b) − 2`,
each value modulo `998244353`.

## Arguments

| Name    | Type        | Role                                               |
| ------- | ----------- | -------------------------------------------------- |
| `a`     | `list[int]` | counts, `0 <= a[i] <= 10^6`, `1 <= len(a) <= 2^15` |
| `b`     | `list[int]` | same as `a`                                        |
| returns | `list[int]` | the convolution, each entry modulo `998244353`     |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
vector<long long> solve(vector<long long>& a, vector<long long>& b);
```

In Rust:

```rust
pub fn solve(a: Vec<u64>, b: Vec<u64>) -> Vec<u64>
```

## Rules

- Return exactly `len(a) + len(b) − 1` numbers, trailing zeros included.

## Example

```
a = [1, 2, 3]   b = [4, 5]
c[0] = 1·4               = 4
c[1] = 1·5 + 2·4         = 13
c[2] = 2·5 + 3·4         = 22
c[3] = 3·5               = 15
result = [4, 13, 22, 15]
```

## How to think about it

The direct double loop costs `len(a) · len(b)`, a billion steps at the benchmark size. Read `a` and `b` as polynomial
coefficients: `c` is the coefficient list of the product. A polynomial of degree `< n` is fixed by its values at `n`
points, and values multiply pointwise. The **FFT** evaluates at the `n`-th roots of unity in `O(n log n)` by splitting
even and odd coefficients, since squaring the `n`-th roots gives the `n/2`-th roots. Multiply the values, then
transform back. Modulo the prime `998244353 = 119·2²³ + 1`, the number `3` generates roots of unity of every
power-of-two order up to 2²³, so the same algorithm runs on exact integers: the **number-theoretic transform** (NTT).

## Tests

Single entries, zeros, lengths that are and are not powers of two, very different lengths, values whose products pass
the modulus, and random lists up to 4,000 entries. Benchmark input: two lists of 32,768 counts. `bench` fails if the
median is over **4000 ms** in Python.
