# A gradient hook

```python
x = torch.tensor([1.0, 2.0], requires_grad=True)
y = x * 3
y.register_hook(lambda g: g * 10)
y.sum().backward()
```

What is `x.grad[0]`?
