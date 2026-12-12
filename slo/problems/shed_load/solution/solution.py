class Admission:
    def __init__(self) -> None:
        self.recent_wait = 0.0

    def on_arrival(self, now: float, queue_length: int, busy: int) -> bool:
        return queue_length < 10 or self.recent_wait < 0.05

    def on_dequeue(self, now: float, enqueued_at: float, deadline: float) -> bool:
        wait = now - enqueued_at
        self.recent_wait = 0.8 * self.recent_wait + 0.2 * wait
        return wait < 0.3
