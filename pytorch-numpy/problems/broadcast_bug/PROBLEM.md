# A broadcasting bug in a loss

Your regression model emits one prediction per example as `pred` of shape `(N, 1)`. A loader returns `y` of shape `(N,)`, with `N > 1`. Why can `((pred - y) ** 2).mean()` report a positive loss even when every prediction equals its paired target?
