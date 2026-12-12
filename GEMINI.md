# CycleGAN Project Rules

- **Goal:** Learn CycleGAN deeply and level up practical ML engineering (building, debugging, and training models). No hand-waving.
- **Dataset:** `summer2winter_yosemite`
- **Resolution:** `128x128`
- **Engineering theme:**
  - Simplest form only: hardcoded numbers, no CLI args, no extensibility or abstractions.
  - Reuse original CycleGAN author's code (`pytorch-CycleGAN-and-pix2pix`) for unimportant/utility parts.
- **Teaching & collaboration:**
  - Work module by module following `PLAN.md`.
  - Highlight important design decisions, hyperparameters, debugging steps, and ML development phases (e.g., smoke tests, shape/gradient checks, overfit-one-batch tests, visual diagnostics).
  - Prompt the user to write the important core parts (model blocks, losses, core training step), then review together.
- **Workflow & sync:**
  - Develop and verify locally in `d:\CycleGan` (execution, shapes, gradient flow, mini-overfit).
  - Sync code via GitHub to Google Colab for real training; save checkpoints and sample images to Google Drive.
- **Execution discipline:** Follow `PLAN.md` in order. Only check off a box after building, verifying, and reviewing it together.
