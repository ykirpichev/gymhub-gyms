def normalize(line):
    """The key two lines are compared by: case and surrounding whitespace do not matter."""
    return line.strip().lower()
