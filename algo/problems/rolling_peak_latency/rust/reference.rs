use std::collections::VecDeque;

// A deque of indices with strictly decreasing latencies: the front is the window's maximum.
// Drop the front once its time falls out of (t - window, t].
pub fn solve(times: Vec<i64>, latencies: Vec<i64>, window: i64) -> Vec<i64> {
    let mut dq: VecDeque<usize> = VecDeque::new();
    let mut out = Vec::with_capacity(times.len());
    for i in 0..times.len() {
        while let Some(&back) = dq.back() {
            if latencies[back] <= latencies[i] {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back(i);
        while times[dq[0]] <= times[i] - window {
            dq.pop_front();
        }
        out.push(latencies[dq[0]]);
    }
    out
}
