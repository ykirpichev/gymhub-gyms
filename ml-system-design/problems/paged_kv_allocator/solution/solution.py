def solve(num_blocks, block_size, ops):
    def blocks(t):
        return -(-t // block_size)

    free = num_blocks
    tokens = {}
    out = []
    for op in ops:
        kind, rid = op[0], op[1]
        if kind == "add":
            need = blocks(op[2])
            if need > free:
                out.append(-1)
                continue
            tokens[rid] = op[2]
            free -= need
        elif kind == "grow":
            t = tokens[rid]
            need = blocks(t + op[2]) - blocks(t)
            if need > free:
                out.append(-1)
                continue
            tokens[rid] = t + op[2]
            free -= need
        else:
            free += blocks(tokens.pop(rid))
        out.append(free)
    return out
