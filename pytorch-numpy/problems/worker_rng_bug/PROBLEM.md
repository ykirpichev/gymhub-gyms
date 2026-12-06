# The augmentation that repeated

```python
class Crops(Dataset):
    def __init__(self, images):
        self.images = images
        self.rng = np.random.default_rng(0)

    def __getitem__(self, i):
        x0 = self.rng.integers(0, 32)
        return self.images[i][:, x0:x0 + 224]
```

With `DataLoader(Crops(images), batch_size=64, num_workers=4)`, you notice that batches 0, 1, 2 and 3 use exactly the same sequence of crop offsets, and so do batches 4 to 7. Why?
