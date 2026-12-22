# Implement BatchNorm in both modes

Implement BatchNorm for images and reproduce what PyTorch does.

`steps` is a list of `[mode, x]`, applied in order to **one** layer. `x` has shape `batch × channels × height × width` and `mode` is `"train"` or `"eval"`. `gamma` and `beta` hold one number per channel.

- **train**: normalize each channel with its mean and variance over batch, height and width (variance with `ddof=0`). Then update the running statistics: `running = (1 − momentum)·running + momentum·batch statistic`, using the **unbiased** variance (`ddof=1`) for the running variance.
- **eval**: normalize with the running statistics and change nothing.
- In both modes: `output = gamma · (x − mean) / sqrt(var + eps) + beta`.

Running means start at 0 and running variances at 1. Return `[outputs, running_mean, running_var]`, with `outputs` as nested lists.
