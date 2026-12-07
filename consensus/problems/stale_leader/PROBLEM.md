# The old leader wakes up

A 5-node cluster's leader, in term 4, is frozen by a 3-second garbage-collection pause. The other four elect a leader
for term 5. The old leader resumes, has not processed any message yet, and still believes it leads term 4. What
happens next?
