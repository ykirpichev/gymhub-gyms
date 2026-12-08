// A persistent segment tree over value ranks: version i counts the first i values. The counts of
// latency[l..r] in any rank range are version r+1 minus version l, so walk both trees down,
// going left while the k-th value is there.
pub fn solve(latency: Vec<i64>, queries: Vec<(usize, usize, usize)>) -> Vec<i64> {
    let mut values = latency.clone();
    values.sort_unstable();
    values.dedup();
    let m = values.len();
    let (mut left, mut right, mut cnt) = (vec![0usize], vec![0usize], vec![0usize]);
    let mut roots = vec![0usize];
    for &v in &latency {
        let x = values.binary_search(&v).unwrap();
        let mut prev = *roots.last().unwrap();
        let clone = |left: &mut Vec<usize>, right: &mut Vec<usize>, cnt: &mut Vec<usize>, node: usize| {
            left.push(left[node]);
            right.push(right[node]);
            cnt.push(cnt[node] + 1);
            cnt.len() - 1
        };
        let root = clone(&mut left, &mut right, &mut cnt, prev);
        let (mut node, mut lo, mut hi) = (root, 0, m - 1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x <= mid {
                let source = left[prev];
                let child = clone(&mut left, &mut right, &mut cnt, source);
                left[node] = child;
                prev = left[prev];
                node = child;
                hi = mid;
            } else {
                let source = right[prev];
                let child = clone(&mut left, &mut right, &mut cnt, source);
                right[node] = child;
                prev = right[prev];
                node = child;
                lo = mid + 1;
            }
        }
        roots.push(root);
    }
    queries
        .iter()
        .map(|&(l, r, k)| {
            let (mut a, mut b, mut k) = (roots[l], roots[r + 1], k);
            let (mut lo, mut hi) = (0, m - 1);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let c = cnt[left[b]] - cnt[left[a]];
                if k <= c {
                    a = left[a];
                    b = left[b];
                    hi = mid;
                } else {
                    k -= c;
                    a = right[a];
                    b = right[b];
                    lo = mid + 1;
                }
            }
            values[lo]
        })
        .collect()
}
