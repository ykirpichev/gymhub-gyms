# Multiply numbers too big for a register

**Level:** hard   **Teaches:** divide and conquer, Karatsuba multiplication, the master method

## Task

A checksum service multiplies very large non-negative integers given as decimal strings. Return the product of `a`
and `b` as a decimal string, without leading zeros.

Work on the digits yourself. In Python, do not turn the whole strings into `int`s; in C++ and Rust there is no
built-in type that big anyway.

## Arguments

| Name    | Type  | Role                                                                   |
| ------- | ----- | ---------------------------------------------------------------------- |
| `a`     | `str` | decimal digits, no leading zeros (except `"0"`), at most 20,000 digits |
| `b`     | `str` | same as `a`                                                            |
| returns | `str` | `a · b` in decimal, no leading zeros                                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
string solve(string& a, string& b);
```

In Rust:

```rust
pub fn solve(a: String, b: String) -> String
```

## Rules

- Either factor may be `"0"`.

## Example

```
a = "1234"   b = "5678"     split at 2 digits: a = 12·10² + 34, b = 56·10² + 78
z2 = 12·56 = 672
z0 = 34·78 = 2652
z1 = (12 + 34)(56 + 78) − z2 − z0 = 46·134 − 672 − 2652 = 2840
a·b = 672·10⁴ + 2840·10² + 2652 = 7006652
result = "7006652"
```

## How to think about it

Schoolbook multiplication of two `n`-digit numbers costs `n²` digit products. Split each number in half:
`x = x1·B + x0`, `y = y1·B + y0`. Then `x·y = x1y1·B² + (x1y0 + x0y1)·B + x0y0`: four half-size products, still
`n²`. Karatsuba's trick: the middle term equals `(x0 + x1)(y0 + y1) − x1y1 − x0y0`, so **three** half-size products
suffice. Recursing gives `T(n) = 3T(n/2) + O(n)`, which is `O(n^log₂3) ≈ O(n^1.585)`. Below a few dozen digits the
schoolbook loop is faster, so switch to it there.

## Tests

Zeros, ones, single digits, carries that ripple through every digit (`999…9 · 999…9`), unequal lengths, and random
numbers up to 4,000 digits. Benchmark input: two 12,000-digit numbers. `bench` fails if the median is over
**5000 ms** in Python.
