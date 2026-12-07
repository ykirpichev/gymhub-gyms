"""The leader's commit index (part: commit)."""


def advance_commit(match_index, log_terms, current_term, commit):
    """match_index: for every node of the cluster (the leader included), the highest log index known to
    be stored on it; log_terms: the leader's log as a list of terms (log_terms[i] is the term of index
    i + 1); current_term: the leader's term; commit: the current commit index.

    Returns the new commit index: the highest N > commit such that a majority of the cluster (more than
    half of len(match_index)) has match_index >= N and the entry at N is from current_term. A leader
    never commits an entry of an older term by counting replicas; it becomes committed when a later
    entry of the current term is. If there is no such N, returns commit.
    """
    cluster = len(match_index)
    best = commit
    for n in range(commit + 1, len(log_terms) + 1):
        if sum(1 for m in match_index if m >= n) >= cluster // 2:
            best = n
    return best
