fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(items: Vec<i64>, k: usize, seed: u64) -> Vec<i64> {
    let mut sample: Vec<i64> = Vec::with_capacity(k);
    for (i, &item) in items.iter().enumerate() {
        if i < k {
            sample.push(item);
        } else {
            let j = mix64(seed.wrapping_add(i as u64)) % (i as u64 + 1);
            if j < k as u64 {
                sample[j as usize] = item;
            }
        }
    }
    sample
}
