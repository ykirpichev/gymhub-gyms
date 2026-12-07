class Admission:
    def __init__(self):
        pass

    def on_arrival(self, now, queue_length, busy):
        return True

    def on_dequeue(self, now, enqueued_at, deadline):
        return True
