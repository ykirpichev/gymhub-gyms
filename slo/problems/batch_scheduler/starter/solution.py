class Scheduler:
    def plan(self, now, waiting, running, kv_used, kv_capacity):
        prefill, free = {}, kv_capacity - kv_used
        for r in waiting:
            if r["to_prefill"] > free:
                break
            prefill[r["id"]] = r["to_prefill"]
            free -= r["to_prefill"]
        return {"prefill": prefill}
