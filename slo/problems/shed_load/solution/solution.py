class Admission:
    def __init__(self):
        self.recent_wait = 0.0

    def on_arrival(self, now, queue_length, busy):
        return queue_length < 10 or self.recent_wait < 0.05

    def on_dequeue(self, now, enqueued_at, deadline):
        wait = now - enqueued_at
        self.recent_wait = 0.8 * self.recent_wait + 0.2 * wait
        return wait < 0.3
