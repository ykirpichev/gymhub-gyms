// Sort by start, keep one running span; when a kernel starts after it ends, close the span
// (add its length) and record the gap.
pub fn solve(kernels: Vec<(i64, i64)>) -> (i64, i64) {
    let mut spans = kernels;
    if spans.is_empty() {
        return (0, 0);
    }
    spans.sort_unstable();
    let (mut busy, mut gap) = (0i64, 0i64);
    let (mut cur_start, mut cur_end) = spans[0];
    for &(start, end) in &spans[1..] {
        if start <= cur_end {
            cur_end = cur_end.max(end);
        } else {
            busy += cur_end - cur_start;
            gap = gap.max(start - cur_end);
            cur_start = start;
            cur_end = end;
        }
    }
    busy += cur_end - cur_start;
    (busy, gap)
}
