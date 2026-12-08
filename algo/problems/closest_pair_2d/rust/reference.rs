// Divide and conquer: sort by x, recurse on halves, merge by y, check the strip around the split.
fn sq(v: i64) -> i64 {
    v * v
}

fn rec(pts: &mut [(i64, i64)], buf: &mut Vec<(i64, i64)>) -> i64 {
    let n = pts.len();
    if n <= 3 {
        let mut best = i64::MAX;
        for i in 0..n {
            for j in i + 1..n {
                best = best.min(sq(pts[i].0 - pts[j].0) + sq(pts[i].1 - pts[j].1));
            }
        }
        pts.sort_by_key(|p| p.1);
        return best;
    }
    let mid = n / 2;
    let mid_x = pts[mid].0;
    let mut best = rec(&mut pts[..mid], buf).min(rec(&mut pts[mid..], buf));
    buf.clear();
    let (mut i, mut j) = (0, mid);
    while i < mid && j < n {
        if pts[i].1 <= pts[j].1 {
            buf.push(pts[i]);
            i += 1;
        } else {
            buf.push(pts[j]);
            j += 1;
        }
    }
    buf.extend_from_slice(&pts[i..mid]);
    buf.extend_from_slice(&pts[j..n]);
    pts.copy_from_slice(buf);
    let strip: Vec<(i64, i64)> = pts.iter().cloned().filter(|p| sq(p.0 - mid_x) < best).collect();
    for i in 0..strip.len() {
        for j in i + 1..strip.len() {
            if sq(strip[j].1 - strip[i].1) >= best {
                break;
            }
            best = best.min(sq(strip[j].0 - strip[i].0) + sq(strip[j].1 - strip[i].1));
        }
    }
    best
}

pub fn solve(mut points: Vec<(i64, i64)>) -> i64 {
    points.sort();
    let mut buf = Vec::with_capacity(points.len());
    rec(&mut points, &mut buf)
}
