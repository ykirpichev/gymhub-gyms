# The reduction in a branch

`warp_sum(v)` is the five-step `__shfl_down_sync(0xffffffff, …)` reduction. A kernel calls it like this:

```cuda
float total = 0.0f;
if (x[i] > 0.0f) {
    total = warp_sum(x[i]);
}
```

For most inputs some lanes take the branch and some do not. What is wrong?
