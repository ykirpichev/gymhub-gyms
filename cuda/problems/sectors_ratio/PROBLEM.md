# Sectors per request

Nsight Compute reports 32 sectors per request for a kernel whose only global loads are one `float` per thread. How
many times more memory traffic is that than the same loads perfectly coalesced?
