// 2-d tree stored implicitly: the median of ids[lo..hi] sits at mid, its halves on either side.
fn build(ids: &mut [usize], pts: &[(i64, i64)], axis: usize) {
    if ids.len() <= 1 {
        return;
    }
    let mid = ids.len() / 2;
    if axis == 0 {
        ids.select_nth_unstable_by_key(mid, |&i| pts[i].0);
    } else {
        ids.select_nth_unstable_by_key(mid, |&i| pts[i].1);
    }
    let (left, right) = ids.split_at_mut(mid);
    build(left, pts, axis ^ 1);
    build(&mut right[1..], pts, axis ^ 1);
}

fn search(ids: &[usize], pts: &[(i64, i64)], axis: usize, q: (i64, i64), best: &mut (i64, usize)) {
    if ids.is_empty() {
        return;
    }
    let mid = ids.len() / 2;
    let i = ids[mid];
    let (px, py) = pts[i];
    let d = (px - q.0) * (px - q.0) + (py - q.1) * (py - q.1);
    if (d, i) < *best {
        *best = (d, i);
    }
    let diff = if axis == 0 { q.0 - px } else { q.1 - py };
    let (near, far) = if diff < 0 { (&ids[..mid], &ids[mid + 1..]) } else { (&ids[mid + 1..], &ids[..mid]) };
    search(near, pts, axis ^ 1, q, best);
    if diff * diff <= best.0 {
        search(far, pts, axis ^ 1, q, best);
    }
}

pub fn solve(points: Vec<(i64, i64)>, queries: Vec<(i64, i64)>) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..points.len()).collect();
    build(&mut ids, &points, 0);
    queries
        .iter()
        .map(|&q| {
            let mut best = (i64::MAX, usize::MAX);
            search(&ids, &points, 0, q, &mut best);
            best.1
        })
        .collect()
}
