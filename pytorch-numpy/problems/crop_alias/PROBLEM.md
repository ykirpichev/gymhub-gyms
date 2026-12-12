# The crop that changed the photo

A thumbnail tool blackens a strip of a grayscale image. Trace the writes back to the source.

```python
import numpy as np

image = np.arange(12).reshape(3, 4)
strip = image.T[1:3]
strip[0, :] = 0
print(image.sum())
```

**What is the sum of the original image buffer after the edit?**
