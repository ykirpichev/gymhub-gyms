class Admission:
    def __init__(self) -> None:
        pass

    def on_arrival(self, now: float, queue_length: int, busy: int) -> bool:
        return True

    def on_dequeue(self, now: float, enqueued_at: float, deadline: float) -> bool:
        return True
