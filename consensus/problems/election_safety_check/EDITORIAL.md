#### Idea
Election safety is a property of the whole history, not of one node, which is why the graders in this gym check it
from the outside, after every step. Remember the first leader of every term; any other node claiming the same term is
the violation.

#### Why leaders of different terms may overlap
Raft does not promise one leader at a time, only one per term. During a partition the old leader still believes it
leads term 3 while the majority side elects a leader for term 4. That is safe because the old leader cannot commit
anything: no majority will accept its term-3 requests once they have seen term 4.

#### Complexity
`O(n)` time, one entry per term.
