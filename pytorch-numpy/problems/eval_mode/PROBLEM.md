# What eval() changes

Your classifier uses `nn.Dropout` and `nn.BatchNorm1d(track_running_stats=True)`. You call `model.eval()` and leave gradient recording enabled. What changes? **Select all that apply.**
