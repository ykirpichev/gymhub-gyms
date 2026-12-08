pub struct Cut {
    pub cost: i64,
    pub links: Vec<usize>,
}

// Dinic: BFS levels in the residual graph, then blocking flow with an iterative DFS that keeps a
// per-node edge pointer. Edge e and e ^ 1 are a link and its reverse.
struct Dinic {
    to: Vec<usize>,
    cap: Vec<i64>,
    adj: Vec<Vec<usize>>,
    level: Vec<i64>,
}

impl Dinic {
    fn new(n: usize) -> Self {
        Dinic { to: Vec::new(), cap: Vec::new(), adj: vec![Vec::new(); n], level: vec![-1; n] }
    }

    fn add(&mut self, u: usize, v: usize, c: i64) {
        self.adj[u].push(self.to.len());
        self.to.push(v);
        self.cap.push(c);
        self.adj[v].push(self.to.len());
        self.to.push(u);
        self.cap.push(0);
    }

    fn bfs(&mut self, src: usize, dst: usize) -> bool {
        self.level.iter_mut().for_each(|l| *l = -1);
        self.level[src] = 0;
        let mut queue = vec![src];
        let mut h = 0;
        while h < queue.len() {
            let u = queue[h];
            h += 1;
            for &e in &self.adj[u] {
                let v = self.to[e];
                if self.cap[e] > 0 && self.level[v] < 0 {
                    self.level[v] = self.level[u] + 1;
                    queue.push(v);
                }
            }
        }
        self.level[dst] >= 0
    }

    fn run(&mut self, src: usize, dst: usize) -> i64 {
        let n = self.adj.len();
        let mut flow = 0;
        while self.bfs(src, dst) {
            let mut it = vec![0usize; n];
            let mut path: Vec<usize> = Vec::new();
            let mut u = src;
            loop {
                if u == dst {
                    let f = path.iter().map(|&e| self.cap[e]).min().unwrap();
                    for &e in &path {
                        self.cap[e] -= f;
                        self.cap[e ^ 1] += f;
                    }
                    flow += f;
                    path.clear();
                    u = src;
                    continue;
                }
                while it[u] < self.adj[u].len() {
                    let e = self.adj[u][it[u]];
                    if self.cap[e] > 0 && self.level[self.to[e]] == self.level[u] + 1 {
                        break;
                    }
                    it[u] += 1;
                }
                if it[u] < self.adj[u].len() {
                    let e = self.adj[u][it[u]];
                    path.push(e);
                    u = self.to[e];
                } else {
                    let e = match path.pop() {
                        Some(e) => e,
                        None => break,
                    };
                    self.level[u] = -1; // dead end: never enter it again in this phase
                    u = self.to[e ^ 1];
                    it[u] += 1;
                }
            }
        }
        flow
    }
}

// Max flow = min cut. After the last phase, `level` marks what src still reaches in the residual
// graph: the cut is every link from that side to the other.
pub fn solve(n: usize, links: Vec<(usize, usize, i64)>, src: usize, dst: usize) -> Cut {
    let mut dinic = Dinic::new(n);
    for &(u, v, c) in &links {
        dinic.add(u, v, c);
    }
    let cost = dinic.run(src, dst);
    let cut = (0..links.len()).filter(|&i| dinic.level[links[i].0] >= 0 && dinic.level[links[i].1] < 0).collect();
    Cut { cost, links: cut }
}
