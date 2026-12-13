import torch
import torch.nn.functional as F

LAMBDA_CYC = 10.0
LAMBDA_ID = 5.0


def gan_loss(pred, target_is_real):
    target = torch.ones_like(pred) if target_is_real else torch.zeros_like(pred)
    return F.mse_loss(pred, target)


def discriminator_loss(pred_real, pred_fake):
    """LSGAN discriminator loss: 0.5 * (MSE(pred_real, 1) + MSE(pred_fake, 0))."""
    return 0.5 * (gan_loss(pred_real, True) + gan_loss(pred_fake, False))

def cycle_loss(real_a, rec_a, real_b, rec_b):
    """Cycle-consistency loss: LAMBDA_CYC * (L1(rec_a, real_a) + L1(rec_b, real_b))."""
    return LAMBDA_CYC*(F.l1_loss(rec_a, real_a) + F.l1_loss(rec_b,real_b))


def identity_loss(real_a, idt_a, real_b, idt_b):
    """Identity loss: LAMBDA_ID * (L1(idt_a, real_a) + L1(idt_b, real_b))."""
    return LAMBDA_ID*(F.l1_loss(idt_a, real_a) + F.l1_loss(idt_b, real_b))
