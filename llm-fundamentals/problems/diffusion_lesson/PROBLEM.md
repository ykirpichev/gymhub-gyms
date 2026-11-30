# Lesson: noise in, images out; pixels in, tokens out

The multimodal track contrasted diffusion with autoregression in a few sentences. This one opens both sides: the
mathematics a diffusion model is trained and sampled with, and the plumbing that lets a language model read images.

##### The forward process in closed form

DDPM adds Gaussian noise in `T` small steps with variances $\beta_t$. Because Gaussians compose, any step can be
sampled directly from the clean data:

$$x_t = \sqrt{\bar\alpha_t}\, x_0 + \sqrt{1 - \bar\alpha_t}\, \epsilon, \qquad \bar\alpha_t = \prod_{s \le t} (1 - \beta_s), \quad \epsilon \sim \mathcal N(0, I)$$

The **signal-to-noise ratio** $\text{SNR}(t) = \bar\alpha_t / (1 - \bar\alpha_t)$ falls from very large (almost clean)
to almost zero (pure noise). A schedule is really a choice of how training time is spread over SNR levels: the linear
schedule of DDPM spends too many steps near pure noise for small images, the cosine schedule fixes that, and higher
resolutions need schedules shifted toward more noise because neighbouring pixels are redundant.

##### What the network predicts

Training is regression: pick `t` at random, noise `x_0` to `x_t`, and ask the network for one of three equivalent
targets, each a linear function of the others given `x_t`:

| target | loss | notes |
|---|---|---|
| noise $\epsilon$ | $\lVert \epsilon_\theta(x_t, t) - \epsilon\rVert^2$ | DDPM; unstable at very low SNR |
| clean data $x_0$ | $\lVert \hat x_0 - x_0\rVert^2$ | blurry at high noise |
| velocity $v = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1 - \bar\alpha_t}\, x_0$ | $\lVert \hat v - v \rVert^2$ | balanced across SNR; used for distillation and video |

##### Sampling: DDPM and DDIM

Sampling runs the process backwards from noise. DDPM's ancestral sampler adds fresh noise at each of the ~1,000
steps. **DDIM** makes the reverse process deterministic and lets you skip steps: from the predicted noise, estimate the
clean image, then re-noise it to the earlier level,

$$\hat x_0 = \frac{x_t - \sqrt{1 - \bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}}, \qquad x_{t'} = \sqrt{\bar\alpha_{t'}}\,\hat x_0 + \sqrt{1 - \bar\alpha_{t'}}\,\hat\epsilon$$

which works with 20 to 50 steps instead of 1,000. Higher-order ODE solvers (DPM-Solver) and distillation (consistency
models, adversarial distillation) bring it down to a handful, or one.

##### Guidance

**Classifier-free guidance** trains one network both with and without the condition (dropping the prompt 10% of the
time), and at sampling time extrapolates from the unconditional prediction toward the conditional one:

$$\hat\epsilon = \hat\epsilon_{\text{uncond}} + w\,(\hat\epsilon_{\text{cond}} - \hat\epsilon_{\text{uncond}})$$

`w = 1` is plain conditional sampling; `w` between 3 and 8 gives images that follow the prompt more closely, with less
diversity and, at high `w`, oversaturated colours. It doubles the cost of each step (two forward passes), which
guidance distillation removes.

##### Latent diffusion, DiT and flow matching

- **Latent diffusion** runs the process in the latent space of an autoencoder: a 512 × 512 × 3 image becomes a
  64 × 64 × 4 latent, 48 times fewer values, and the decoder adds back the fine detail. Stable Diffusion and almost every
  modern image and video model work this way.
- **Diffusion transformers (DiT)** replace the U-Net with a transformer over latent patches, conditioned through
  adaptive layer norm; they scale like language models and power current image and video generators.
- **Flow matching / rectified flow** trains the network to predict the velocity of a straight path from noise to data,
  `x_t = (1 − t) x_0 + t ε` with target `ε − x_0`. Straighter paths need fewer sampling steps, and it is the objective
  of Stable Diffusion 3, Flux and many video models.

##### Vision into a language model

A ViT cuts an image into patches (14 × 14 or 16 × 16 pixels), embeds each as a token, and runs a transformer over
them. A 336 × 336 image with 14-pixel patches is `24 × 24 = 576` tokens. A vision-language model connects such an
encoder (often CLIP- or SigLIP-trained) to an LLM:

- a **projector** (an MLP) maps each patch embedding into the LLM's embedding space, and the image tokens are placed in
  the sequence like words (LLaVA, most open VLMs);
- or **cross-attention** layers let the text attend to image features without putting them in the sequence (Flamingo,
  some Llama vision models);
- high-resolution images are tiled ("any resolution") or encoded at native aspect ratio, and token counts are reduced
  by pooling or pixel shuffle, because image tokens dominate the context and the prefill cost.

Training goes in stages: align the projector on captions with the encoder and LLM frozen, then fine-tune on
instruction data. Vision-language-action models extend the same recipe to robot actions as output tokens.

##### Where to go next
- *Denoising Diffusion Probabilistic Models* (Ho et al.); *Denoising Diffusion Implicit Models* (Song et al.);
  *Classifier-Free Diffusion Guidance* (Ho and Salimans); *High-Resolution Image Synthesis with Latent Diffusion
  Models* (Rombach et al.); *Scalable Diffusion Models with Transformers* (Peebles and Xie); *Flow Matching for
  Generative Modeling* (Lipman et al.).
- *An Image is Worth 16x16 Words* (Dosovitskiy et al.); *Visual Instruction Tuning* (LLaVA, Liu et al.).
- The ML coding gym's classifier-free guidance exercise.
