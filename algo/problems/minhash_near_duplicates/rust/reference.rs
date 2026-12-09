use std::collections::{BTreeSet, HashMap};

fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

pub fn solve(docs: Vec<Vec<u64>>, b: usize, r: usize, min_agree: usize) -> Vec<Vec<usize>> {
    let k = b * r;
    let salts: Vec<u64> = (0..k as u64).map(mix64).collect();
    let sigs: Vec<Vec<u64>> = docs
        .iter()
        .map(|doc| {
            let mut toks = doc.clone();
            toks.sort_unstable();
            toks.dedup();
            let hs: Vec<u64> = toks.into_iter().map(mix64).collect();
            salts.iter().map(|&s| hs.iter().map(|&h| h ^ s).min().unwrap()).collect()
        })
        .collect();
    let mut cand: BTreeSet<(usize, usize)> = BTreeSet::new();
    for band in 0..b {
        let mut buckets: HashMap<&[u64], Vec<usize>> = HashMap::new();
        for (d, sig) in sigs.iter().enumerate() {
            buckets.entry(&sig[band * r..(band + 1) * r]).or_insert_with(Vec::new).push(d);
        }
        for group in buckets.values() {
            for x in 0..group.len() {
                for y in x + 1..group.len() {
                    cand.insert((group[x], group[y]));
                }
            }
        }
    }
    cand.into_iter()
        .filter(|&(a, c)| sigs[a].iter().zip(&sigs[c]).filter(|(x, y)| x == y).count() >= min_agree)
        .map(|(a, c)| vec![a, c])
        .collect()
}
