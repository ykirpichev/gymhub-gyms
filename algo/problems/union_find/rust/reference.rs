pub enum Op {
    Union(usize, usize),
    Same(usize, usize),
}

fn find(parent: &mut Vec<usize>, mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]]; // path halving
        x = parent[x];
    }
    x
}

// Union by size with path halving: near-constant time per operation.
pub fn solve(n: usize, ops: Vec<Op>) -> Vec<bool> {
    let mut parent: Vec<usize> = (0..n).collect();
    let mut size = vec![1usize; n];
    let mut answers = Vec::new();
    for op in ops {
        match op {
            Op::Same(a, b) => answers.push(find(&mut parent, a) == find(&mut parent, b)),
            Op::Union(a, b) => {
                let (mut ra, mut rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    if size[ra] < size[rb] {
                        std::mem::swap(&mut ra, &mut rb);
                    }
                    parent[rb] = ra;
                    size[ra] += size[rb];
                }
            }
        }
    }
    answers
}
