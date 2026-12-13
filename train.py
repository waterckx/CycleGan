import csv
import itertools
import os
import time
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from dataset import UnpairedImageDataset, denorm
from image_pool import ImagePool
from losses import cycle_loss, discriminator_loss, gan_loss, identity_loss
from networks import Discriminator, Generator, init_weights

# Hardcoded hyperparameters (paper defaults for 128x128 CycleGAN)
DATA_ROOT = "datasets/summer2winter_yosemite"
OUT_DIR = "outputs"
EPOCHS = 200
DECAY_START = 100
LR = 0.0002
BETAS = (0.5, 0.999)
BATCH_SIZE = 1
NUM_WORKERS = 4
SAMPLE_EVERY = 5


def set_requires_grad(nets, requires_grad):
    """Toggle requires_grad on a list of networks (from pytorch-CycleGAN-and-pix2pix)."""
    for net in nets:
        for p in net.parameters():
            p.requires_grad = requires_grad


def build_state(device):
    """Create the 4 initialized networks, 3 Adam optimizers, 3 LR schedulers, and 2 pools.

    Domain A = summer, Domain B = winter (summer2winter_yosemite).
    """
    G_A2B = Generator().to(device)
    G_B2A = Generator().to(device)
    D_A = Discriminator().to(device)
    D_B = Discriminator().to(device)
    for net in (G_A2B, G_B2A, D_A, D_B):
        init_weights(net)

    # G_A2B.parameters() and G_B2A.parameters() are iterators; itertools.chain combines them
    # into one sequence so a single Adam optimizer updates both generators together.
    opt_G = torch.optim.Adam(
        itertools.chain(G_A2B.parameters(), G_B2A.parameters()), lr=LR, betas=BETAS
    )
    opt_D_A = torch.optim.Adam(D_A.parameters(), lr=LR, betas=BETAS)
    opt_D_B = torch.optim.Adam(D_B.parameters(), lr=LR, betas=BETAS)

    def lr_lambda(epoch):
        return 1.0 - max(0, epoch - DECAY_START) / float(EPOCHS - DECAY_START + 1)

    sched_G = torch.optim.lr_scheduler.LambdaLR(opt_G, lr_lambda)
    sched_D_A = torch.optim.lr_scheduler.LambdaLR(opt_D_A, lr_lambda)
    sched_D_B = torch.optim.lr_scheduler.LambdaLR(opt_D_B, lr_lambda)

    return {
        "G_A2B": G_A2B,
        "G_B2A": G_B2A,
        "D_A": D_A,
        "D_B": D_B,
        "opt_G": opt_G,
        "opt_D_A": opt_D_A,
        "opt_D_B": opt_D_B,
        "sched_G": sched_G,
        "sched_D_A": sched_D_A,
        "sched_D_B": sched_D_B,
        "pool_A": ImagePool(),
        "pool_B": ImagePool(),
    }


def train_step_G(G_A2B, G_B2A, D_A, D_B, opt_G, real_a, real_b):
    """One Generator update step (both G_A2B and G_B2A).

    Returns:
        fake_a, fake_b: generated tensors (to be reused by train_step_D).
        stats: dict of scalar floats {"G_total", "G_adv", "cyc", "idt"}.
    """
    set_requires_grad([D_A, D_B], False)
    opt_G.zero_grad(set_to_none=True) # what does set to non do?
    fake_b = G_A2B(real_a)
    rec_a = G_B2A(fake_b)
    fake_a = G_B2A(real_b)
    rec_b = G_A2B(fake_a)
    idt_b  = G_A2B(real_b) 
    idt_a = G_B2A(real_a)
    loss_adv = gan_loss(D_B(fake_b), True) + gan_loss(D_A(fake_a), True)
    loss_cyc = cycle_loss(real_a, rec_a, real_b, rec_b)
    loss_idt = identity_loss(real_a, idt_a, real_b, idt_b)
    loss_G   = loss_adv + loss_cyc + loss_idt
    loss_G.backward()
    opt_G.step()
    return fake_a, fake_b, {"G_total": loss_G.item(), "G_adv": loss_adv.item(), "cyc": loss_cyc.item(), "idt": loss_idt.item()}
    #explain what .item does and why we need it


def train_step_D(D_A, D_B, opt_D_A, opt_D_B, pool_A, pool_B, real_a, real_b, fake_a, fake_b):
    """One Discriminator update step (both D_A and D_B).

    Returns:
        stats: dict of scalar floats {"D_A", "D_B"}.
    """
    set_requires_grad([D_A, D_B], True )
    opt_D_A.zero_grad(set_to_none = True)
    # NOT a larger tensor and NOT always the same image:
    # fake_a is (1, 3, 128, 128) -> fake_a_for_D is STILL (1, 3, 128, 128).
    # After 50 steps, 50% of the time fake_a_for_D is an OLDER fake swapped out of pool_A.images
    # (while this new fake_a is stored in its slot); the other 50% it is this new fake_a (detached).
    fake_a_for_D = pool_A.query(fake_a)
    # Brilliant catch! Calling D_A(all_real) and D_A(all_fake) separately with BatchNorm would leak
    # "real-batch vs fake-batch" stats across samples (a classic GAN bug) AND fails at batch_size=1.
    # InstanceNorm normalizes each image independently, so there is zero cross-image batch leakage.
    loss_D_A = discriminator_loss(D_A(real_a), D_A(fake_a_for_D))
    loss_D_A.backward()
    opt_D_A.step()

    opt_D_B.zero_grad(set_to_none=True)
    fake_b_for_D = pool_B.query(fake_b)
    loss_D_B = discriminator_loss(D_B(real_b), D_B(fake_b_for_D))
    loss_D_B.backward()
    opt_D_B.step()

    return {"D_A": loss_D_A.item(), "D_B": loss_D_B.item()}


@torch.no_grad()
def save_samples(G_A2B, G_B2A, fixed_a, fixed_b, path):
    """Save grid of [real_A | fake_B | rec_A | real_B | fake_A | rec_B]."""
    # Good catch: save prior training modes so we restore them instead of blindly forcing .train().
    was_train_a2b, was_train_b2a = G_A2B.training, G_B2A.training
    G_A2B.eval()
    G_B2A.eval()
    fake_b = G_A2B(fixed_a)
    rec_a = G_B2A(fake_b)
    fake_a = G_B2A(fixed_b)
    rec_b = G_A2B(fake_a)
    # fixed_a is (4, 3, 128, 128) -> size(0) == 4 samples.
    # save_image(..., nrow=6) fills left-to-right 6 per row, so for each sample i we extend
    # its 6 images in order -> 24 tensors stacked to (24, 3, 128, 128) = a 4x6 grid.
    rows = []
    for i in range(fixed_a.size(0)):
        rows.extend([fixed_a[i], fake_b[i], rec_a[i], fixed_b[i], fake_a[i], rec_b[i]])
    # Yes: save_image expects [0, 1] floats (multiplies by 255 for PNG); denorm maps [-1, 1] -> [0, 1].
    grid = denorm(torch.stack(rows, dim=0))
    save_image(grid, path, nrow=6)
    G_A2B.train(was_train_a2b)
    G_B2A.train(was_train_b2a)


def train(data_root=DATA_ROOT, out_dir=OUT_DIR):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    samples_dir = os.path.join(out_dir, "samples")
    weights_dir = os.path.join(out_dir, "weights")
    os.makedirs(samples_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "history.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "G_total", "G_adv", "cyc", "idt", "D_A", "D_B"])

    # The downloaded dataset is already pre-split into 4 folders on disk: trainA, trainB, testA, testB.
    # UnpairedImageDataset uses f"{split}A" / f"{split}B" (dataset.py lines 22-23) to pick which folders to load.
    train_ds = UnpairedImageDataset(data_root, split="train")
    test_ds = UnpairedImageDataset(data_root, split="test")
    # Paper default: with InstanceNorm, batch_size=1 works cleanly, keeps VRAM low (4 nets + 6 forward passes),
    # and empirically gives sharper translations than larger batches in image-to-image GANs.
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
    )

    # Grab 4 fixed test images for consistent visual progress grids
    fixed_a = torch.stack([test_ds[i][0] for i in range(4)]).to(device)
    fixed_b = torch.stack([test_ds[i][1] for i in range(4)]).to(device)

    s = build_state(device)

    for epoch in range(EPOCHS):
        t0 = time.time()
        sums = {"G_total": 0.0, "G_adv": 0.0, "cyc": 0.0, "idt": 0.0, "D_A": 0.0, "D_B": 0.0}

        for real_a, real_b in train_loader:
            real_a = real_a.to(device)
            real_b = real_b.to(device)

            fake_a, fake_b, g_stats = train_step_G(
                s["G_A2B"], s["G_B2A"], s["D_A"], s["D_B"], s["opt_G"], real_a, real_b
            )
            d_stats = train_step_D(
                s["D_A"], s["D_B"], s["opt_D_A"], s["opt_D_B"],
                s["pool_A"], s["pool_B"], real_a, real_b, fake_a, fake_b,
            )
            for k, v in g_stats.items():
                sums[k] += v
            for k, v in d_stats.items():
                sums[k] += v

        # Step LR schedulers once per epoch
        s["sched_G"].step()
        s["sched_D_A"].step()
        s["sched_D_B"].step()

        n = len(train_loader)
        lr = s["opt_G"].param_groups[0]["lr"]
        avgs = {k: sums[k] / n for k in sums}
        print(
            f"Epoch {epoch + 1:3d}/{EPOCHS} ({time.time() - t0:.1f}s) | lr={lr:.6f} | "
            f"G={avgs['G_total']:.3f} (adv={avgs['G_adv']:.3f}, cyc={avgs['cyc']:.3f}, idt={avgs['idt']:.3f}) | "
            f"D_A={avgs['D_A']:.3f} D_B={avgs['D_B']:.3f}"
        )
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([
                epoch + 1, lr, avgs["G_total"], avgs["G_adv"], avgs["cyc"], avgs["idt"], avgs["D_A"], avgs["D_B"]
            ])

        if (epoch + 1) % SAMPLE_EVERY == 0 or epoch == 0:
            save_samples(
                s["G_A2B"], s["G_B2A"], fixed_a, fixed_b,
                os.path.join(samples_dir, f"epoch_{epoch + 1:03d}.png"),
            )
            torch.save(
                {"G_A2B": s["G_A2B"].state_dict(), "G_B2A": s["G_B2A"].state_dict()},
                os.path.join(weights_dir, "latest_generators.pth"),
            )


if __name__ == "__main__":
    train()
