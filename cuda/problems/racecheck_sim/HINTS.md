## Hint 1

Per epoch, keep for each address the set of threads that wrote it and the set that read it.

## Hint 2

One writer and a reader other than that writer make a read-write hazard; a thread reading its own write is fine.
