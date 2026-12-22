# Decode a day of GPS

Label each second of a GPS trace with a transport mode, using a hidden Markov model with `S` states.

`start[s]`, `move[a][b]` (from state `a` to `b`) and `emit[s][o]` are probabilities, and some of them are 0. `seen` holds the observation indices, up to 100,000 of them.

Return `[path, log_prob]`: a most likely state sequence and the natural log of its joint probability with the observations. If every path has probability 0, return `[None, None]`. If several paths tie, any is accepted.
