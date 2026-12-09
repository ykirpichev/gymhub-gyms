fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(urls: Vec<u64>, m: u64, k: usize) -> Vec<usize> {
    let mut bits = vec![false; m as usize];
    let mut pos = vec![0usize; k];
    let mut dropped = Vec::new();
    for (i, &url) in urls.iter().enumerate() {
        let h1 = mix64(url);
        let h2 = mix64(h1);
        let mut seen = true;
        for j in 0..k {
            pos[j] = (h1.wrapping_add((j as u64).wrapping_mul(h2)) % m) as usize;
            if !bits[pos[j]] {
                seen = false;
            }
        }
        if seen {
            dropped.push(i);
        } else {
            for &p in &pos {
                bits[p] = true;
            }
        }
    }
    dropped
}
