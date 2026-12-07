# Why random timeouts?

Five nodes all use an election timeout of exactly 200 ms, measured from the last heartbeat. The leader crashes. Every
follower received its last heartbeat at nearly the same time, and votes for itself when it becomes a candidate. What
happens?
