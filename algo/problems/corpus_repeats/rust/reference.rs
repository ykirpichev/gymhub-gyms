// Prefix doubling: sort suffixes by (rank of the first k chars, rank of the next k chars), double k
// until every rank is distinct. Then Kasai's algorithm: the LCP with the previous suffix in sorted
// order drops by at most one from one text position to the next.
fn suffix_array(text: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let n = text.len();
    let mut sa: Vec<usize> = (0..n).collect();
    let mut rank: Vec<i64> = text.iter().map(|&b| b as i64).collect();
    let mut k = 1;
    loop {
        let key = |i: usize| (rank[i], if i + k < n { rank[i + k] } else { -1 });
        sa.sort_unstable_by_key(|&i| key(i));
        let mut next = vec![0i64; n];
        for i in 1..n {
            next[sa[i]] = next[sa[i - 1]] + if key(sa[i - 1]) < key(sa[i]) { 1 } else { 0 };
        }
        rank = next;
        if rank[sa[n - 1]] == n as i64 - 1 || k >= n {
            break;
        }
        k *= 2;
    }
    let mut lcp = vec![0usize; n];
    let mut h = 0;
    for i in 0..n {
        let p = rank[i] as usize;
        if p == 0 {
            h = 0;
            continue;
        }
        let j = sa[p - 1];
        while i + h < n && j + h < n && text[i + h] == text[j + h] {
            h += 1;
        }
        lcp[p] = h;
        h = h.saturating_sub(1);
    }
    (sa, lcp)
}

// Every suffix contributes its length minus the prefix it shares with the previous suffix in
// sorted order; the largest LCP is the longest substring that occurs twice.
pub fn solve(text: String) -> (i64, String) {
    let n = text.len() as i64;
    let (sa, lcp) = suffix_array(text.as_bytes());
    let distinct = n * (n + 1) / 2 - lcp.iter().sum::<usize>() as i64;
    let (mut best, mut at) = (0, 0);
    for (i, &h) in lcp.iter().enumerate() {
        if h > best {
            best = h;
            at = i;
        }
    }
    (distinct, text[sa[at]..sa[at] + best].to_string())
}
