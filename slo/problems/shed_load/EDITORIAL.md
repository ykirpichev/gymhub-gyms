#### What admitting everything does
With 700 arriving and 400 served per second, the queue grows by 300 every second. After a second, a new request waits
longer than the client's 500 ms timeout; after a few, longer than its 1 s deadline. Every request the server runs from
then on is for a client that has given up, so goodput falls to zero, and when the service recovers at t = 40 s it still
has thousands of stale requests to work through.

#### The fix: shed on queueing delay
Keep the queue short in **time**, not in count. The reference keeps a moving average of how long dequeued requests
waited and rejects new arrivals while it is above 50 ms, the core idea of CoDel. Rejected clients learn in half a
millisecond and spend a retry from their budget, or give up quickly. The requests that are admitted wait little and
finish well within the deadline, so nearly all of the server's capacity becomes goodput. Two details matter:

- **Admit while the queue is short** (`queue_length < 10`). Without it, a high average shuts the door, nothing is
  dequeued, the average never updates, and the server rejects everything forever.
- **Drop stale work at dequeue** (`wait < 0.3`): a request that already waited 300 ms is unlikely to make its client's
  timeout, so running it is wasted capacity.

#### Why a length limit is fragile
A limit of 40 queued requests is about 100 ms of waiting at 400 per second, but 200 ms at 200 per second, and the length
that is right for one slowdown is wrong for the next. Waiting time is the quantity the SLO is about, so shed on it.

#### Pitfalls
- Rejecting slowly (after a timeout) instead of immediately: a slow "no" costs the client as much as a slow "yes".
- Dropping at dequeue only: the queue still fills to the point where everything waits about one timeout.
