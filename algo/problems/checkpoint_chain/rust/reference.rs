// longest[i]: the longest strictly decreasing chain starting at i (patience sorting from the
// right). Then build the chain greedily from the left, taking the first index that still allows
// a chain of the needed length: that gives the lexicographically smallest indices.
pub fn solve(losses: Vec<f64>) -> Vec<usize> {
    let n = losses.len();
    let mut longest = vec![0usize; n];
    let mut tails: Vec<f64> = Vec::new();
    for i in (0..n).rev() {
        let pos = tails.partition_point(|&t| t < losses[i]);
        if pos == tails.len() {
            tails.push(losses[i]);
        } else {
            tails[pos] = losses[i];
        }
        longest[i] = pos + 1;
    }
    let mut chain = Vec::new();
    let (mut need, mut bound, mut i) = (tails.len(), f64::INFINITY, 0usize);
    while need > 0 {
        while longest[i] < need || losses[i] >= bound {
            i += 1;
        }
        chain.push(i);
        bound = losses[i];
        need -= 1;
        i += 1;
    }
    chain
}
