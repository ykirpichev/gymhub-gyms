# The augmentation that repeated

```python
import numpy as np
import torch
from torch.utils.data import Dataset

class Crops(Dataset):
    def __init__(self, images: list[torch.Tensor]) -> None:
        self.images = images
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> torch.Tensor:
        x0 = self.rng.integers(0, 32)
        return self.images[i][:, x0:x0 + 224]
```

Assume at least 512 grayscale images, each shaped `(height, 256)`. With `DataLoader(Crops(images), batch_size=64, num_workers=4)`, you notice that batches 0, 1, 2 and 3 use exactly the same sequence of crop offsets, and so do batches 4 to 7. Why?
