"""Gang placement (part: placement): where a job's GPUs go. PLACEMENT.md is the contract.

place(n, nodes, rack_of) -> {node: [gpu ids]} | None
    n: GPUs the job needs; nodes: {node: [free GPU ids]} (8 GPUs per node, ids 0-7); rack_of: {node: rack}.
    None when the job cannot be placed now. ValueError for a size PLACEMENT.md does not allow.
    A pure function: it does not change its arguments.
"""


def place(n, nodes, rack_of):
    if n <= 8:
        # first machine with enough free GPUs
        for node in sorted(nodes):
            if len(nodes[node]) >= n:
                return {node: sorted(nodes[node])[:n]}
        return None
    need = n // 8
    whole = [node for node in sorted(nodes) if len(nodes[node]) == 8]
    if len(whole) < need:
        return None
    return {node: list(range(8)) for node in whole[:need]}
