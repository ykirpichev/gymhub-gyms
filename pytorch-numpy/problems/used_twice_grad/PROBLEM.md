# A variable used twice

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * x
z = y + y * x
z.backward()
```

What is `x.grad`?
