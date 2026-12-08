use std::cmp::Reverse;
use std::collections::BinaryHeap;

// Successive shortest paths: Dijkstra on reduced costs with Johnson potentials.
pub fn solve(n: usize, links: Vec<(usize, usize, i64, i64)>, source: usize, sink: usize, need: i64) -> Vec<i64> {
    let mut to = Vec::new();
    let mut cap = Vec::new();
    let mut cost = Vec::new();
    let mut adj = vec![Vec::new(); n];
    for &(u, v, c, w) in &links {
        adj[u].push(to.len());
        to.push(v);
        cap.push(c);
        cost.push(w);
        adj[v].push(to.len());
        to.push(u);
        cap.push(0);
        cost.push(-w);
    }
    const INF: i64 = i64::MAX / 4;
    let mut potential = vec![0i64; n];
    let mut dist = vec![INF; n];
    let mut via = vec![0usize; n];
    let (mut flow, mut total) = (0i64, 0i64);
    while flow < need {
        for d in dist.iter_mut() {
            *d = INF;
        }
        dist[source] = 0;
        let mut heap = BinaryHeap::new();
        heap.push(Reverse((0i64, source)));
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &e in &adj[u] {
                if cap[e] == 0 {
                    continue;
                }
                let v = to[e];
                let nd = d + cost[e] + potential[u] - potential[v];
                if nd < dist[v] {
                    dist[v] = nd;
                    via[v] = e;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        if dist[sink] >= INF {
            break;
        }
        for v in 0..n {
            if dist[v] < INF {
                potential[v] += dist[v];
            }
        }
        let mut push = need - flow;
        let mut v = sink;
        while v != source {
            push = push.min(cap[via[v]]);
            v = to[via[v] ^ 1];
        }
        v = sink;
        while v != source {
            cap[via[v]] -= push;
            cap[via[v] ^ 1] += push;
            v = to[via[v] ^ 1];
        }
        flow += push;
        total += push * (potential[sink] - potential[source]);
    }
    vec![flow, total]
}
