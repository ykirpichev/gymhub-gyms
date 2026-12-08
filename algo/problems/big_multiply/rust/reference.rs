// Karatsuba on base-10^4 limbs, least significant first; carries only once, at the end.
const BASE: i64 = 10_000;

fn multiply(x: &[i64], y: &[i64]) -> Vec<i64> {
    let n = x.len();
    let mut out = vec![0i64; 2 * n];
    if n <= 32 {
        for i in 0..n {
            if x[i] != 0 {
                for j in 0..n {
                    out[i + j] += x[i] * y[j];
                }
            }
        }
        return out;
    }
    let h = n / 2;
    let (x0, x1) = x.split_at(h);
    let (y0, y1) = y.split_at(h);
    let z0 = multiply(x0, y0);
    let z2 = multiply(x1, y1);
    let mut xs = x1.to_vec();
    let mut ys = y1.to_vec();
    for i in 0..h {
        xs[i] += x0[i];
        ys[i] += y0[i];
    }
    let mut z1 = multiply(&xs, &ys);
    for (i, v) in z0.iter().enumerate() {
        out[i] += v;
        z1[i] -= v;
    }
    for (i, v) in z2.iter().enumerate() {
        out[i + 2 * h] += v;
        z1[i] -= v;
    }
    for (i, v) in z1.iter().enumerate() {
        out[i + h] += v;
    }
    out
}

fn limbs(s: &str, n: usize) -> Vec<i64> {
    let bytes = s.as_bytes();
    let mut out = vec![0i64; n];
    let mut end = bytes.len();
    let mut k = 0;
    while end > 0 {
        let start = end.saturating_sub(4);
        out[k] = bytes[start..end].iter().fold(0, |acc, d| acc * 10 + (d - b'0') as i64);
        end = start;
        k += 1;
    }
    out
}

pub fn solve(a: String, b: String) -> String {
    let n = ((a.len() + 3) / 4).max((b.len() + 3) / 4);
    let mut c = multiply(&limbs(&a, n), &limbs(&b, n));
    let mut carry = 0;
    for v in c.iter_mut() {
        carry += *v;
        *v = carry % BASE;
        carry /= BASE;
    }
    while carry > 0 {
        c.push(carry % BASE);
        carry /= BASE;
    }
    while c.len() > 1 && *c.last().unwrap() == 0 {
        c.pop();
    }
    let mut out = c.last().unwrap().to_string();
    for v in c[..c.len() - 1].iter().rev() {
        out.push_str(&format!("{:04}", v));
    }
    out
}
