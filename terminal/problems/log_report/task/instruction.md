# Summarize an access log

On-call wants a one-line command that tells them what a web server has been doing. Write
`/app/report.sh` so that `bash /app/report.sh <logfile>` prints a short report.

Each request in the log is one line in this shape:

```
203.0.113.7 - - [06/Dec/2026:10:15:32 +0000] "GET /api/items HTTP/1.1" 503 1234
```

That is: client IP, two dashes, a timestamp in brackets, the quoted request, the status code (3 digits)
and the response size in bytes (a number, or `-`).

Print exactly these lines, nothing else:

```
requests <number of valid request lines>
errors <how many of them have a status of 500 or more>
top <ip> <count>
```

with one `top` line per client, **at most 3**, the busiest client first. Clients with the same count
are ordered by IP as a plain string (byte order, `LC_ALL=C`). With no valid lines, print
`requests 0`, `errors 0` and no `top` lines.

Lines that don't match the shape above (blank lines, truncated lines, junk) are **ignored**: they are
not requests and are not counted anywhere.

There is a sample log in `/app/sample.log`; `bash /app/check.sh` compares your output on it with the
expected one. The hidden tests use other logs, made fresh for every check, up to 50,000 lines; each run
has 5 seconds. You can use any tool in the image (bash, coreutils, grep, sed, awk, python3).
