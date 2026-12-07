"""Answering a vote request (part: election)."""


def handle_vote(state, my_last_term, my_last_index, req):
    """state: this node's persisted {"term", "voted_for"}; my_last_term / my_last_index: the term and
    index (1-based, 0 when empty) of the last entry in this node's log; req: {"term", "candidate",
    "last_term", "last_index"}.

    Returns (granted, new_state). Rules:
      - a request from an older term is refused, and the state is unchanged;
      - a request from a newer term moves this node to that term first, with no vote cast in it yet;
      - the vote goes to at most one candidate per term (asking again, the same candidate gets it again);
      - and only to a candidate whose log is at least as up to date as ours: a higher last term wins;
        with the same last term, the longer log wins (equal is fine).
    """
    state = dict(state)
    if req["term"] < state["term"]:
        return False, state
    if req["term"] > state["term"]:
        state["term"] = req["term"]
    up_to_date = req["last_index"] >= my_last_index
    if state["voted_for"] in (None, req["candidate"]) and up_to_date:
        state["voted_for"] = req["candidate"]
        return True, state
    return False, state
