# CycleGAN Learning Plan (`128x128`, `summer2winter_yosemite`)

## Phase 0: Environment & Repo Setup
- [x] Check local Python / PyTorch environment (CPU / GPU).
- [x] Initialize git repo, `.gitignore`, and connect GitHub remote.

## Phase 1: Core Architectures (`networks.py`)
- [x] Concept review: 6-block ResNet Generator (128x128), 70x70 PatchGAN Discriminator, InstanceNorm, reflection padding, `init_weights`.
- [x] Implement `networks.py` (user writes core blocks; original `init_weights` reused).
- [x] Verify: dummy `128x128` forward-pass shape check & parameter count check.

## Phase 2: Losses & Replay Buffer (`losses.py`, `image_pool.py`)
- [x] Concept review: LSGAN (MSE), cycle-consistency (L1, `lambda=10`), identity (L1, `lambda=5`), `ImagePool` (size `50`).
- [x] Implement `losses.py` (user writes core losses) and `image_pool.py` (original author's code).
- [x] Verify: unit-test losses on dummy tensors (expected values, zero-loss sanity cases).

## Phase 3: Data Pipeline (`dataset.py`)
- [x] Concept review: unpaired `trainA` / `trainB` loading, `128x128` transforms, `[-1, 1]` normalization.
- [x] Implement `dataset.py` (minimal loader).
- [x] Verify: tensor shape, dtype, value range (`[-1, 1]`), and denormalization round-trip.

## Phase 4: Training Loop & Local Verification (`train.py`, `sanity_check.py`)
- [x] Concept review: alternating G/D updates, `requires_grad` toggling, `.detach()`, Adam (`lr=0.0002`, `beta1=0.5`), linear LR decay, AMP vs FP32, checkpointing & sample grid logging.
- [x] Implement `train.py` (user writes core G/D step; utility/logging scaffolding provided).
- [x] Local ML verification (`sanity_check.py`):
  - [x] Smoke test: 2 full steps execute cleanly locally.
  - [x] Gradient-flow check: non-zero, finite gradients across all 4 networks (`G_A2B`, `G_B2A`, `D_A`, `D_B`).
  - [x] Gradient-isolation check: D untouched during G step; G untouched during D step.
  - [x] Overfit test: losses drop cleanly on a tiny 1-2 image batch.

## Phase 5: Colab Training & Diagnostics (`colab_train.ipynb`)
- [x] Push verified code to GitHub.
- [x] Create thin `colab_train.ipynb` (pull repo, mount Google Drive, download `summer2winter_yosemite`, run `train.py`).
- [ ] Train on Colab GPU and inspect sample grids & loss curves.

## Phase 6 (Optional): ML Debugging Drills (Fault Injection)
- [ ] Walk through `sanity_check.py` and revisit how each verification check was built.
- [ ] Concept review: systematic ML debugging checklist (data stats, loss curves, grad norms, activation/weight stats, sample grids).
- [ ] Blind drill 1 (instability): diagnose exploding / NaN gradients from telemetry without reading the injected bug.
- [ ] Blind drill 2 (silent bug): diagnose a training bug that still runs without crashing (e.g., data range, gradient flow, or detach/isolation issue).
- [ ] Blind drill 3 (GAN dynamics): diagnose training collapse / $D$ overpowering $G$ or dead/vanishing gradients.

## Phase 7 (Optional): Advanced Training Techniques
- [ ] Full checkpoint save & mid-run resume (model + optimizer + scheduler states).
- [ ] AMP / FP16 mixed-precision training with `GradScaler` (and comparing speed/stability vs FP32).
