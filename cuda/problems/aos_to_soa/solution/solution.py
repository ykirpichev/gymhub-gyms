def solve(aos: list[float], fields: int) -> list[int | list[list[float]]]:
    soa = [aos[f::fields] for f in range(fields)]
    return [soa, fields, 1]
