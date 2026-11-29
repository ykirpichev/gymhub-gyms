# Memory traffic of a radix sort

You sort 2²⁸ `uint32` keys with an LSD radix sort that uses 8-bit digits. Every pass reads all keys once to build the
histogram, then reads them again and writes them once for the scatter. How many gigabytes (10⁹ bytes) of memory traffic
is that in total?
