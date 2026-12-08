// Events (time, kind, delta): at equal times frees (kind 0) come before allocations (kind 1).
// Apply every event of one time, then compare with the peak.
pub fn solve(allocs: Vec<(i64, i64, i64)>) -> (i64, i64) {
    let mut events: Vec<(i64, u8, i64)> = Vec::with_capacity(2 * allocs.len());
    for &(start, end, size) in &allocs {
        events.push((end, 0, -size));
        events.push((start, 1, size));
    }
    events.sort_unstable();
    let (mut live, mut peak, mut peak_time) = (0i64, 0i64, 0i64);
    let mut i = 0;
    while i < events.len() {
        let t = events[i].0;
        while i < events.len() && events[i].0 == t {
            live += events[i].2;
            i += 1;
        }
        if live > peak {
            peak = live;
            peak_time = t;
        }
    }
    (peak, peak_time)
}
