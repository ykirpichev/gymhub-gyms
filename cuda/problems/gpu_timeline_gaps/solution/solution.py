def solve(intervals: list[list[int]]) -> list[int]:
    if not intervals:
        return [0, 0, 0]
    spans = sorted(intervals)
    busy = 0
    longest = 0
    run_start, run_end = spans[0]
    for start, end in spans[1:]:
        if start > run_end:
            busy += run_end - run_start
            longest = max(longest, start - run_end)
            run_start, run_end = start, end
        else:
            run_end = max(run_end, end)
    busy += run_end - run_start
    window = max(end for _, end in intervals) - spans[0][0]
    return [busy, window - busy, longest]
