use std::collections::VecDeque;

// A deque of indices whose values decrease from front to back: the front is the window's max.
pub fn solve(nums: Vec<i64>, k: usize) -> Vec<i64> {
    let mut window: VecDeque<usize> = VecDeque::new();
    let mut out = Vec::with_capacity(nums.len().saturating_sub(k) + 1);
    for i in 0..nums.len() {
        while let Some(&back) = window.back() {
            if nums[back] <= nums[i] {
                window.pop_back();
            } else {
                break;
            }
        }
        window.push_back(i);
        if window[0] + k <= i {
            window.pop_front();
        }
        if i + 1 >= k {
            out.push(nums[window[0]]);
        }
    }
    out
}
