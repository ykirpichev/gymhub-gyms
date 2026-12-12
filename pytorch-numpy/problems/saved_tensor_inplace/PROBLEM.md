# The saved tensor that went missing

Two variants of the same code:

```python
# A
a = torch.randn(3, requires_grad=True)
b = a * 2
c = b.relu()
b.add_(1)
c.sum().backward()

# B
a = torch.randn(3, requires_grad=True)
b = a * 2
c = b.exp()
b.add_(1)
c.sum().backward()
```

In eager PyTorch, which outcome and explanation are correct?
