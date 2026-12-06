# Backward twice

```python
x = torch.randn(4, requires_grad=True)
loss = (x.exp() * x).sum()
loss.backward()
loss.backward()
```

The second call raises *"Trying to backward through the graph a second time"*. Why?
