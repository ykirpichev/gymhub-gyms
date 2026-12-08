// Quickselect with a random pivot and a Dutch-flag (three-way) partition, in place.
pub fn solve(mut values: Vec<i64>, k: usize) -> i64 {
    let mut seed: u64 = 12345;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let (mut lo, mut hi, target) = (0usize, values.len(), k - 1);
    loop {
        let pivot = values[lo + (next() % (hi - lo) as u64) as usize];
        let (mut lt, mut i, mut gt) = (lo, lo, hi);
        while i < gt {
            if values[i] < pivot {
                values.swap(lt, i);
                lt += 1;
                i += 1;
            } else if values[i] > pivot {
                gt -= 1;
                values.swap(i, gt);
            } else {
                i += 1;
            }
        }
        if target < lt {
            hi = lt;
        } else if target < gt {
            return pivot;
        } else {
            lo = gt;
        }
    }
}
