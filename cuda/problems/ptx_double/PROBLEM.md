# Spot the precision bug in PTX

The PTX of a `float` kernel's inner loop contains these lines. What do they tell you?

```
ld.global.f32   %f1, [%rd4];
cvt.f64.f32     %fd1, %f1;
mul.f64         %fd2, %fd1, 0d3FE0000000000000;
cvt.rn.f32.f64  %f2, %fd2;
st.global.f32   [%rd5], %f2;
```
