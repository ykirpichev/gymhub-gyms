# Receptive field of a conv stack

`layers` lists the convolution and pooling layers of a network from input to output, each as
`[kernel, stride, dilation]`. Return `[r, j]`: the receptive field of one output unit along one axis, and the jump
(the distance in input pixels between neighbouring output units). With no layers, both are 1.
