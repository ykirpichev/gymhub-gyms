## Hint 1
`codecs.getincrementaldecoder("utf-8")(errors="replace")` keeps incomplete bytes between calls. Pass `final=True` when the stream ends.

## Hint 2
Keep `held`, the text not yet shown. Add one character, then ask two questions in order: does `held` end with a stop string? If not, what is the longest end of `held` that is a prefix of a stop string?

## Hint 3
Everything before that longest end can be shown. `held` then stays shorter than the longest stop string, so each character costs a constant amount of work.
