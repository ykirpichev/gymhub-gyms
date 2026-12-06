# All-reduce traffic under tensor parallelism

A model with **80 layers** and hidden size **8,192** runs with tensor parallelism in **BF16**. Each layer does
**two** all-reduces of the hidden state (after attention and after the MLP). How many **MB** of activations are
all-reduced per token for one full forward pass? Use 1 MB = ${10^6}$ bytes.
