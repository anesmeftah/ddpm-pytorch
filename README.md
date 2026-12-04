# Diffusion Models from Scratch

A from-scratch PyTorch implementation of diffusion models, based on
[*Deep Unsupervised Learning using Nonequilibrium Thermodynamics*](https://arxiv.org/abs/1503.03585) (Sohl-Dickstein et al., 2015).
The model is trained and evaluated on the MNIST handwritten digits dataset.

## Overview

A diffusion model learns to generate data by reversing a gradual noising process:

1. **Forward process**: noise is added to an image step by step over `T` timesteps until it becomes pure Gaussian noise.
2. **Reverse process**: a neural network learns to remove that noise one step at a time, so it can turn random noise back into a realistic image.


## Forward Diffusion

Any noisy image `x_t` can be sampled directly from the clean image `x_0`:

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)
$$

where $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$.

## Project Structure

```
DiffusionModels/
├── main.ipynb   # Data loading and diffusion model implementation
└── data/        # MNIST dataset (downloaded automatically)
```

## Getting Started

```bash
pip install torch torchvision jupyter
jupyter notebook main.ipynb
```

MNIST is downloaded to `data/` automatically on first run.

## Reference

Sohl-Dickstein, J., Weiss, E., Maheswaranathan, N., & Ganguli, S. (2015).
*Deep Unsupervised Learning using Nonequilibrium Thermodynamics*. ICML 2015.
[arXiv:1503.03585](https://arxiv.org/abs/1503.03585)
