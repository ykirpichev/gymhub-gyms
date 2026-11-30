# Receptive field of a conv stack

`layers` lists the convolution and pooling layers of a network from input to output, each as
`[kernel, stride, dilation]`. Compute the receptive field of one output unit along one axis, and the jump (the
distance in input pixels between neighbouring output units):

```
r = 1; j = 1
for each layer: r = r + (kernel - 1) * dilation * j;  j = j * stride
```

Return `[r, j]`.
