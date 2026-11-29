# A shuffle off the end

All 32 lanes execute `r = __shfl_down_sync(0xffffffff, v, 4);`. What does lane 30 get in `r`?
