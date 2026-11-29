#### Approach

The recurrence tracks two numbers. The jump says how far apart, in input pixels, two neighbouring units of the current
layer are; a layer with kernel `k` and dilation `d` adds `(k − 1)·d` neighbours on its own grid, so `(k − 1)·d·j`
input pixels. Stride does not enlarge the receptive field of the layer that has it; it multiplies the jump, so every
later layer grows faster. Dilation grows the field without downsampling, which is why WaveNet and segmentation
networks use dilations that double: the field grows exponentially with depth at full resolution.

**Interview focus:** the recurrence, and why the effective receptive field is smaller than this number.
