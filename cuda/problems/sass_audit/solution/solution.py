def solve(lines: list[str]) -> list[list[int | str]]:
    categories = {
        "global": {"LDG", "STG"},
        "shared": {"LDS", "STS"},
        "local": {"LDL", "STL"},
        "double": {"DADD", "DMUL", "DFMA", "F2F"},
        "tensor": {"HMMA"},
        "barrier": {"BAR"},
        "atomic": {"ATOM", "ATOMG", "ATOMS"},
    }
    counts = {}
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        mnemonic = parts[0].split(".")[0]
        for name, members in categories.items():
            if mnemonic in members:
                counts[name] = counts.get(name, 0) + 1
    return [[name, counts[name]] for name in sorted(counts)]
