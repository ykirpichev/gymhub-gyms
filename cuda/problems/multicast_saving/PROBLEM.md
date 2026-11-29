# What multicast saves

Two blocks form a cluster and compute neighbouring tiles of C in the same rows. At every K step each block needs one
tile of A and one tile of B, all of the same size in bytes. The two blocks need the **same** tile of A and different
tiles of B. With TMA multicast the shared tile is fetched once for both. By what percentage does the number of tiles
fetched from global memory drop?
