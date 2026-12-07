import re
import unicodedata


def normalize_line(line):
    """The key two lines are compared by: Unicode compatibility forms, case and whitespace runs
    do not matter."""
    line = unicodedata.normalize("NFKC", line)
    return re.sub(r"\s+", " ", line).strip().casefold()


normalize = normalize_line  # old name, still used by dedupe
