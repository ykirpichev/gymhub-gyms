# The slow Thrust loop

```cuda
thrust::device_vector<float> v(1 << 20);
…
float sum = 0;
for (size_t i = 0; i < v.size(); i++) sum += v[i];
```

This loop takes seconds. Why?
