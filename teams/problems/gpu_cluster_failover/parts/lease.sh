#!/bin/bash
# Part "lease": one read, one cas, takeover bumps the token (even our own expired lease), stop acting skew early.
set -e
cat > /app/gpusched/lease.py <<'PY'
"""Leader lease (part: lease): at most one scheduler replica acts at a time, and every command it sends
carries a fencing token that only grows.

The lease lives in the coordination store under key "lease" as {"holder": str, "expires": int,
"token": int}. store.get(key) -> (version, value or None); store.cas(key, version, value) -> bool writes
only if the key's version is still `version` (0 for a key that does not exist yet). Times are the
caller's own clock, in ticks.

acquire(store, me, now, ttl) -> int | None
    Read the lease once, then decide:
      - no lease: create {"holder": me, "expires": now + ttl, "token": 1};
      - expired (now >= expires), whoever held it, me included: take it over with token + 1;
      - held by me and not expired: renew it: expires = now + ttl, same token;
      - held by someone else and not expired: return None.
    Write with one cas on the version read; if the cas fails, return None. On success return the token
    now held.
still_leader(lease, me, now, skew) -> bool
    May `me` act right now? Only if the lease (the value, or None) is held by me and now + skew < expires:
    clocks drift by up to `skew` ticks, so a holder stops acting that early.
"""


def acquire(store, me, now, ttl):
    version, lease = store.get("lease")
    if lease is None:
        new = {"holder": me, "expires": now + ttl, "token": 1}
    elif now >= lease["expires"]:
        new = {"holder": me, "expires": now + ttl, "token": lease["token"] + 1}
    elif lease["holder"] == me:
        new = {"holder": me, "expires": now + ttl, "token": lease["token"]}
    else:
        return None
    return new["token"] if store.cas("lease", version, new) else None


def still_leader(lease, me, now, skew):
    return bool(lease) and lease.get("holder") == me and now + skew < lease.get("expires", 0)
PY
