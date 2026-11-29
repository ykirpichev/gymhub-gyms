import heapq


def solve(num_blocks, block_size, ops):
    free = list(range(num_blocks))
    heapq.heapify(free)
    tokens, table, failed = {}, {}, []
    for i, op in enumerate(ops):
        if op[0] == "append":
            seq, n = op[1], op[2]
            total = tokens.get(seq, 0) + n
            need = -(-total // block_size) - len(table.get(seq, []))
            if need > len(free):
                failed.append(i)
                continue
            blocks = table.setdefault(seq, [])
            for _ in range(need):
                blocks.append(heapq.heappop(free))
            tokens[seq] = total
        elif op[0] == "free":
            for b in table.pop(op[1], []):
                heapq.heappush(free, b)
            tokens.pop(op[1], None)
    return {"tables": table, "free": len(free), "failed": failed}
