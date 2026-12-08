// Number-theoretic transform modulo 998244353 (primitive root 3).
const MOD: u64 = 998_244_353;
const ROOT: u64 = 3;

fn power(mut base: u64, mut e: u64) -> u64 {
    let mut r = 1;
    base %= MOD;
    while e > 0 {
        if e & 1 == 1 {
            r = r * base % MOD;
        }
        base = base * base % MOD;
        e >>= 1;
    }
    r
}

fn transform(a: &mut [u64], invert: bool) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let mut w = power(ROOT, (MOD - 1) / len as u64);
        if invert {
            w = power(w, MOD - 2);
        }
        let half = len / 2;
        let mut pw = vec![1u64; half];
        for k in 1..half {
            pw[k] = pw[k - 1] * w % MOD;
        }
        for s in (0..n).step_by(len) {
            for k in 0..half {
                let u = a[s + k];
                let v = a[s + k + half] * pw[k] % MOD;
                a[s + k] = (u + v) % MOD;
                a[s + k + half] = (u + MOD - v) % MOD;
            }
        }
        len <<= 1;
    }
    if invert {
        let inv = power(n as u64, MOD - 2);
        for x in a.iter_mut() {
            *x = *x * inv % MOD;
        }
    }
}

pub fn solve(a: Vec<u64>, b: Vec<u64>) -> Vec<u64> {
    let need = a.len() + b.len() - 1;
    let mut size = 1;
    while size < need {
        size <<= 1;
    }
    let mut fa = a.clone();
    let mut fb = b.clone();
    fa.resize(size, 0);
    fb.resize(size, 0);
    transform(&mut fa, false);
    transform(&mut fb, false);
    for i in 0..size {
        fa[i] = fa[i] * fb[i] % MOD;
    }
    transform(&mut fa, true);
    fa.truncate(need);
    fa
}
