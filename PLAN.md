# CycleGAN Learning Plan (`128x128`, `summer2winter_yosemite`)

## Phase 0: Environment & Repo Setup
- [x] Check local Python / PyTorch environment (CPU / GPU).
- [x] Initialize git repo, `.gitignore`, and connect GitHub remote.

## Phase 1: Core Architectures (`networks.py`)
- [ ] Concept review: 6-block ResNet Generator (128x128), 70x70 PatchGAN Discriminator, InstanceNorm, reflection padding, `init_weights`.
- [ ] Implement `networks.py` (user writes core blocks; original `init_weights` reused).
- [ ] Verify: dummy `128x128` forward-pass shape check & parameter count check.

## Phase 2: Losses & Replay Buffer (`losses.py`, `image_pool.py`)
- [ ] Concept review: LSGAN (MSE), cycle-consistency (L1, `lambda=10`), identity (L1, `lambda=5`), `ImagePool` (size `50`).
- [ ] Implement `losses.py` (user writes core losses) and `image_pool.py` (original author's code).
- [ ] Verify: unit-test losses on dummy tensors (expected values, zero-loss sanity cases).

## Phase 3: Data Pipeline (`dataset.py`)
- [ ] Concept review: unpaired `trainA` / `trainB` loading, `128x128` transforms, `[-1, 1]` normalization.
- [ ] Implement `dataset.py` (minimal loader).
- [ ] Verify: tensor shape, dtype, value range (`[-1, 1]`), and denormalization round-trip.

## Phase 4: Training Loop & Local Verification (`train.py`, `sanity_check.py`)
- [ ] Concept review: alternating G/D updates, `requires_grad` toggling, `.detach()`, Adam (`lr=0.0002`, `beta1=0.5`), linear LR decay, AMP, checkpointing & sample grid logging.
- [ ] Implement `train.py` (user writes core G/D step; utility/logging scaffolding provided).
- [ ] Local ML verification (`sanity_check.py`):
  - [ ] Smoke test: 2 full steps execute cleanly locally.
  - [ ] Gradient-flow check: non-zero, finite gradients across all 4 networks (`G_A2B`, `G_B2A`, `D_A`, `D_B`).
  - [ ] Gradient-isolation check: D untouched during G step; G untouched during D step.
  - [ ] Overfit test: losses drop cleanly on a tiny 1-2 image batch.

## Phase 5: Colab Training & Diagnostics (`colab_train.ipynb`)
- [ ] Push verified code to GitHub.
- [ ] Create thin `colab_train.ipynb` (pull repo, mount Google Drive, download `summer2winter_yosemite`, run `train.py`).
- [ ] Train on Colab GPU, inspect sample grids & loss curves, and verify checkpoint resume.
