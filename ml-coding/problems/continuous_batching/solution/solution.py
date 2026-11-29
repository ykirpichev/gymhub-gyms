def solve(requests, slots):
    order = sorted(range(len(requests)), key=lambda i: (requests[i][0], i))
    waiting = list(order)
    running = {}
    finish = [None] * len(requests)
    t = 0
    while waiting or running:
        while waiting and len(running) < slots and requests[waiting[0]][0] <= t:
            i = waiting.pop(0)
            running[i] = requests[i][1]
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                del running[i]
                finish[i] = t + 1
        t += 1
    return finish
