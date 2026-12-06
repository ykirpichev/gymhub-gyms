# Which tensors have .grad?

```python
w = torch.randn(3, requires_grad=True)
h = w * 2
h.retain_grad()
z = h.sin()
loss = z.sum()
loss.backward()
```

Which of these tensors have a `.grad` that is not `None` after this code? **Select all that apply.**
