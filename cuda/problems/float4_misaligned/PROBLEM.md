# A misaligned float4 load

Every lane of a warp loads one `float4` (16 bytes); lane `i` reads bytes `8 + 16i` to `8 + 16i + 15`. How many 32-byte
sectors does the request touch?
