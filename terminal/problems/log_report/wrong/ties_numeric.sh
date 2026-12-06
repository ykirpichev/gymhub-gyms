#!/bin/bash
# Wrong: breaks ties by IP as a version number (10.0.0.9 before 10.0.0.10), not by bytes.
cat > /app/report.sh <<'SH'
#!/bin/bash
export LC_ALL=C
grep -E '^[^ ]+ - - \[[^]]*\] "[^"]*" [0-9]{3} ([0-9]+|-)$' -- "$1" | awk '
  { n++; if ($(NF-1) >= 500) e++; c[$1]++ }
  END { printf "requests %d\nerrors %d\n", n, e; for (ip in c) printf "%d %s\n", c[ip], ip }' |
  { read -r a; echo "$a"; read -r b; echo "$b"; sort -k1,1nr -k2,2V | head -n 3 | awk '{print "top", $2, $1}'; }
SH
