# Retries all the way down

A user request goes through three services, each calling the next: frontend, API, storage. Each of the three makes up
to 4 attempts (1 try plus 3 retries) when its call fails. During a storage outage, how many calls can reach storage for
one user request?
