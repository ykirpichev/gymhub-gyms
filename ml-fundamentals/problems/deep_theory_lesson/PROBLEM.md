# Lesson: architecture is a prior

A two-layer network can approximate any continuous function (the universal approximation theorem), so expressiveness
is never the real question. The questions are which functions a network finds *easily*, from how much data, and
whether gradient descent can train it at all. Architecture answers the first two; residuals and normalization answer
the third.

##### Inductive biases

| architecture | built-in assumption | consequence |
|---|---|---|
| MLP | none beyond smoothness | needs the most data; no notion of position or neighbourhood |
| CNN | locality and translation **equivariance** (shared kernels) | few parameters, sample-efficient on images and audio |
| RNN | sequential processing, a fixed-size state | handles any length, but long-range credit assignment is hard and training is sequential |
| transformer | almost none: every token attends to every token | needs much data or pretraining, then scales best; position must be added explicitly |
| GNN | permutation invariance over neighbours | molecules, social graphs, meshes |

Pooling turns equivariance (a shifted input gives a shifted feature map) into approximate **invariance** (the same
class). Vision transformers beat CNNs only with large pretraining datasets or strong augmentation: with less data, the
CNN's prior is worth more than the transformer's flexibility.

##### Receptive fields

A unit's receptive field is the region of the input it can see. For a stack of convolutions with kernels $k_l$,
strides $s_l$ and dilations $d_l$, the receptive field grows by $(k_l - 1)\,d_l \cdot j_{l-1}$ at layer `l`, where the
**jump** $j_{l-1} = \prod_{m < l} s_m$ is the distance in input pixels between neighbouring units of the previous
layer. Strides and dilations grow it fast; stacks of 3×3 kernels grow it linearly. Two 3×3 layers see 5×5 with fewer
parameters (18 against 25 per channel pair) and an extra non-linearity, which is VGG's argument. The *effective*
receptive field is smaller still: the gradient concentrates in the centre.

##### Residual connections and gradient flow

A residual block computes $x_{l+1} = x_l + F(x_l)$. Its Jacobian is $I + \partial F / \partial x$, so the gradient
reaching layer `l` from the loss contains a direct path, a product of identities, that never vanishes however deep the
network is. Without it, the gradient is a product of `L` Jacobians and shrinks or grows exponentially. Residual
networks also behave like ensembles of shallower paths, and they start close to the identity function, which makes the
early optimization easy.

##### The normalization family

All of them standardize activations with a mean and a variance and then apply a learned scale and shift; they differ
in **which axes** the statistics are computed over.

| method | statistics over | notes |
|---|---|---|
| BatchNorm | the batch (and spatial positions), per channel | needs a reasonable batch; running averages at inference; a train/test discrepancy |
| LayerNorm | the features of one example | independent of the batch; the transformer default |
| GroupNorm | groups of channels of one example | CNNs with small batches (detection, segmentation) |
| RMSNorm | features of one example, no mean | cheaper than LayerNorm; modern LLMs |

Normalization smooths the loss surface and makes the scale of the weights irrelevant to the output, which is what
allows larger learning rates.

##### Double descent and overparameterization

Classical theory says test error is U-shaped in model size. Large networks show **double descent**: test error rises
as the model approaches the size where it can just interpolate the training data (zero training error, with the
fit forced through every noisy label), then falls again as the model grows beyond it. Among the many interpolating
solutions, gradient descent tends to find smooth, low-norm ones (**implicit regularization**). The peak is worst with
label noise and is softened by regularization. In practice: bigger is often better if you train and regularize it
properly, and "more parameters than examples" is not by itself a reason to expect overfitting.

##### Self-supervised objectives

Most of a modern model's knowledge comes from labels it makes itself:

- **next-token prediction** (GPT): predict the next token; generative, scales smoothly.
- **masked modeling** (BERT, MAE): reconstruct hidden tokens or patches from the rest; bidirectional context.
- **contrastive learning** (SimCLR, CLIP): pull two views (or an image and its caption) together and push other pairs
  apart; learns embeddings for retrieval and zero-shot classification.
- **self-distillation** (DINO, BYOL): match a teacher network that is a moving average of the student, without
  negatives.

##### Where to go next
- *Deep Residual Learning for Image Recognition* (He et al.); *Layer Normalization* (Ba et al.); *Deep Double Descent*
  (Nakkiran et al.); *Understanding the Effective Receptive Field* (Luo et al.).
- The LLM and GenAI course for the transformer in depth.
