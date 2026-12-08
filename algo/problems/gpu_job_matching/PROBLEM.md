# Placing jobs on compatible GPUs (bipartite matching)

**Level:** hard   **Teaches:** bipartite matching, augmenting paths (Kuhn's algorithm), Hopcroft-Karp, König's theorem

## Task

A scheduler has `jobs` jobs numbered `0 .. jobs-1` and `gpus` GPUs numbered `0 .. gpus-1`. A pair `[j, g]` in `fits` says job `j` can run on GPU `g` (enough memory, the right architecture, the right region). Each GPU runs at most one job and each job needs one GPU.

Return the largest number of jobs that can be placed at the same time.

## Arguments

| Name    | Type              | Role                                         |
| ------- | ----------------- | -------------------------------------------- |
| `jobs`  | `int`             | number of jobs, `>= 1`                       |
| `gpus`  | `int`             | number of GPUs, `>= 1`                       |
| `fits`  | `list[list[int]]` | `[j, g]`: job `j` can run on GPU `g`         |
| returns | `int`             | size of a maximum matching                   |

## In C++ and Rust

Solve it in Python, C++ or Rust. In C++ the function is:

```cpp
int solve(int jobs, int gpus, vector<vector<int>>& fits);
```

In Rust:

```rust
pub fn solve(jobs: usize, gpus: usize, fits: Vec<(usize, usize)>) -> usize
```

## Rules

- A pair can be listed more than once.
- A job with no compatible GPU stays unplaced.

## Example

```
jobs = 3   gpus = 3
fits = [[0, 0], [0, 1], [1, 0], [2, 1], [2, 2]]

greedy in job order: job 0 -> GPU 0, job 1 finds GPU 0 taken, job 2 -> GPU 1     2 placed
better: job 1 -> GPU 0, job 0 -> GPU 1, job 2 -> GPU 2                           3 placed

result = 3
```

## How to think about it

Start with any placement. A job that is still unplaced may take a GPU if that GPU's job can move to another GPU, whose job can move again, and so on, ending at a free GPU. Such a chain is an **augmenting path**: it alternates "could run on" and "currently runs on" and ends at a free GPU, and flipping it places one more job. When no augmenting path exists, the placement is maximum (Berge's theorem). Hopcroft-Karp finds many shortest augmenting paths at once per BFS phase.

## Tests

One job, no fits, duplicate pairs, more jobs than GPUs and the reverse, a greedy trap, a perfect matching that needs long chains, and random graphs. Benchmark input: 30,000 jobs, 30,000 GPUs and 150,000 pairs. `bench` fails if the median is over **2000 ms** in Python.
