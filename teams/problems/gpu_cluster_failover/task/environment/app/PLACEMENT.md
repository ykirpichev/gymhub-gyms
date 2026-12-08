# GPU placement policy (infra team, v4)

The contract for `gpusched/placement.py`. Training jobs run as gangs: every GPU at once or none. Machines
have 8 GPUs; GPUs 0-1, 2-3, 4-5 and 6-7 share a fast link, and so do 0-3 and 4-7. Racks share a fast
network; across racks is slow. These rules keep jobs on fast links and keep big holes open for big jobs.

## Sizes

A job asks for 1, 2, 4 or 8 GPUs (one machine), or a multiple of 8 above 8 (whole machines). Any other
size is refused with ValueError (the submit tool rounds up; something is wrong if it reaches us).

## One machine (1, 2, 4 or 8 GPUs)

1. **Aligned blocks only.** A job of n GPUs gets an aligned block: GPUs `s .. s+n-1` with `s` a multiple
   of n, all free. (1 GPU: any free GPU. 8: the whole machine.)
2. **Best fit.** Of the machines that have such a block, use the one with the **fewest free GPUs** (ties:
   the smallest machine name). Filling busy machines first keeps empty machines for big jobs.
3. **Keep buddies whole.** On that machine, take the block whose *buddy* (the other half of the aligned
   block of 2n that contains it) has the fewest free GPUs, counting the block's own GPUs; ties: the lowest
   block. For n = 8 there is only one block.

## Whole machines (16, 24, ...)

4. A job of 8m GPUs gets m machines with all 8 GPUs free, **all in one rack**. Of the racks with at least
   m such machines, use the one with the fewest (best fit; ties: the smallest rack name), and in it the m
   machines with the smallest names.

## Always

5. Never place part of a gang. If the rules find nothing, the answer is "not now" (None).
6. Machine and rack names compare as strings.

## Worked examples

Free GPUs: `n0: [1, 2, 3, 6, 7]`, `n1: [0, 1, 2, 3, 4, 5, 6, 7]`, `n2: [4, 5]`.

- 1 GPU: n2 has the fewest free (2), but its block choice: GPU 4 (buddy pair 4-5 has 2 free) or 5 (same)
  -> lowest: `{"n2": [4]}`.
- 2 GPUs: n2 has the pair 4-5 -> `{"n2": [4, 5]}`.
- 4 GPUs: n0 has no free aligned quad (0 is busy, 4-5 are busy), n2 neither -> n1, quad 0-3 or 4-7, buddies
  equal -> lowest: `{"n1": [0, 1, 2, 3]}`.
- With `n0: [1, 2, 3, 6, 7]` only, 1 GPU: GPU 1's pair (0-1) has 1 free, GPU 2's pair has 2, GPU 6's
  pair has 2 -> `{"n0": [1]}`. 2 GPUs: pairs 2-3 (its quad 0-3 has 3 free) and 6-7 (quad 4-7 has 2 free)
  -> `{"n0": [6, 7]}`.
