import re

_SPACE = re.compile(r"\s+")


def normalize(line):
    """The key two lines are compared by: case and whitespace runs do not matter."""
    return _SPACE.sub(" ", line).strip().lower()
