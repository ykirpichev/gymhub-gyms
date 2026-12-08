use std::time::{SystemTime, UNIX_EPOCH};

// Rolling hash modulo 2^61 - 1 with a random base; binary search the common-prefix length per query.
const MOD: u64 = (1 << 61) - 1;

fn mul(a: u64, b: u64) -> u64 {
    let c = a as u128 * b as u128;
    let r = (c & MOD as u128) as u64 + (c >> 61) as u64;
    if r >= MOD {
        r - MOD
    } else {
        r
    }
}

pub fn solve(text: String, queries: Vec<(usize, usize)>) -> Vec<usize> {
    let t = text.as_bytes();
    let n = t.len();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1);
    let base = (nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15) % (MOD - 100_000)) + 100_000;
    let mut h = vec![0u64; n + 1];
    let mut pw = vec![1u64; n + 1];
    for i in 0..n {
        h[i + 1] = (mul(h[i], base) + t[i] as u64) % MOD;
        pw[i + 1] = mul(pw[i], base);
    }
    let span = |i: usize, len: usize| (h[i + len] + MOD - mul(h[i], pw[len])) % MOD;
    queries
        .iter()
        .map(|&(a, b)| {
            let (mut lo, mut hi) = (0, n - a.max(b));
            while lo < hi {
                let mid = (lo + hi + 1) / 2;
                if span(a, mid) == span(b, mid) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        })
        .collect()
}
