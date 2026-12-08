// A stack of indices with increasing heights. When a lower bar arrives, each taller bar popped
// is the shortest of a rectangle that spans from the new stack top to just before the new bar.
pub fn solve(heights: Vec<i64>) -> i64 {
    let n = heights.len();
    let mut stack: Vec<usize> = Vec::with_capacity(n);
    let mut best = 0i64;
    for i in 0..=n {
        let h = if i < n { heights[i] } else { 0 };
        while let Some(&top) = stack.last() {
            if heights[top] < h {
                break;
            }
            stack.pop();
            let width = match stack.last() {
                Some(&left) => i - left - 1,
                None => i,
            };
            best = best.max(heights[top] * width as i64);
        }
        stack.push(i);
    }
    best
}
