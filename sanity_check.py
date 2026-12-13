import math
import torch

from train import build_state, train_step_D, train_step_G


def _grad_norm(net):
    total = 0.0
    for p in net.parameters():
        if p.grad is not None:
            total += p.grad.detach().pow(2).sum().item()
    return math.sqrt(total)


def _snapshot_weights(net):
    return [p.detach().clone() for p in net.parameters()]


def _weights_unchanged(net, snap):
    return all(torch.equal(p.detach(), old) for p, old in zip(net.parameters(), snap))


def test_smoke(device):
    """1. Smoke test: 2 full alternating steps execute cleanly with finite losses."""
    s = build_state(device)
    for step in range(2):
        real_a = torch.rand(1, 3, 128, 128, device=device) * 2 - 1
        real_b = torch.rand(1, 3, 128, 128, device=device) * 2 - 1
        fake_a, fake_b, g_stats = train_step_G(
            s["G_A2B"], s["G_B2A"], s["D_A"], s["D_B"], s["opt_G"], real_a, real_b
        )
        d_stats = train_step_D(
            s["D_A"], s["D_B"], s["opt_D_A"], s["opt_D_B"],
            s["pool_A"], s["pool_B"], real_a, real_b, fake_a, fake_b,
        )
        all_stats = {**g_stats, **d_stats}
        for k, v in all_stats.items():
            assert math.isfinite(v), f"Non-finite loss {k}={v} at step {step}"
    print(f"[PASS] Smoke test (2 steps): { {k: round(v, 3) for k, v in all_stats.items()} }")


def test_gradient_flow(device):
    """2. Gradient-flow check: every param in all 4 nets gets finite, non-zero grads."""
    s = build_state(device)
    real_a = torch.rand(1, 3, 128, 128, device=device) * 2 - 1
    real_b = torch.rand(1, 3, 128, 128, device=device) * 2 - 1

    fake_a, fake_b, _ = train_step_G(
        s["G_A2B"], s["G_B2A"], s["D_A"], s["D_B"], s["opt_G"], real_a, real_b
    )
    train_step_D(
        s["D_A"], s["D_B"], s["opt_D_A"], s["opt_D_B"],
        s["pool_A"], s["pool_B"], real_a, real_b, fake_a, fake_b,
    )

    norms = {}
    for name in ("G_A2B", "G_B2A", "D_A", "D_B"):
        net = s[name]
        for pname, p in net.named_parameters():
            assert p.grad is not None, f"{name}.{pname} has None grad"
            assert torch.isfinite(p.grad).all(), f"{name}.{pname} has NaN/Inf grad"
            assert p.grad.abs().sum().item() > 0.0, f"{name}.{pname} has zero grad"
        norms[name] = round(_grad_norm(net), 3)
    print(f"[PASS] Gradient-flow check (all params finite & non-zero): grad norms = {norms}")


def test_gradient_isolation(device):
    """3. Gradient-isolation check: D untouched during G step; G untouched during D step."""
    s = build_state(device)
    real_a = torch.rand(1, 3, 128, 128, device=device) * 2 - 1
    real_b = torch.rand(1, 3, 128, 128, device=device) * 2 - 1

    # Part A: G step must NOT populate D grads or change D weights
    snap_da, snap_db = _snapshot_weights(s["D_A"]), _snapshot_weights(s["D_B"])
    snap_ga, snap_gb = _snapshot_weights(s["G_A2B"]), _snapshot_weights(s["G_B2A"])

    fake_a, fake_b, _ = train_step_G(
        s["G_A2B"], s["G_B2A"], s["D_A"], s["D_B"], s["opt_G"], real_a, real_b
    )

    for name in ("D_A", "D_B"):
        for pname, p in s[name].named_parameters():
            assert p.grad is None, f"{name}.{pname} leaked a gradient during G step!"
    assert _weights_unchanged(s["D_A"], snap_da), "D_A weights changed during G step!"
    assert _weights_unchanged(s["D_B"], snap_db), "D_B weights changed during G step!"
    assert not _weights_unchanged(s["G_A2B"], snap_ga), "G_A2B weights did not update!"
    assert not _weights_unchanged(s["G_B2A"], snap_gb), "G_B2A weights did not update!"

    # Part B: D step must NOT populate G grads or change G weights
    s["opt_G"].zero_grad(set_to_none=True)
    snap_ga, snap_gb = _snapshot_weights(s["G_A2B"]), _snapshot_weights(s["G_B2A"])
    snap_da, snap_db = _snapshot_weights(s["D_A"]), _snapshot_weights(s["D_B"])

    train_step_D(
        s["D_A"], s["D_B"], s["opt_D_A"], s["opt_D_B"],
        s["pool_A"], s["pool_B"], real_a, real_b, fake_a, fake_b,
    )

    for name in ("G_A2B", "G_B2A"):
        for pname, p in s[name].named_parameters():
            assert p.grad is None, f"{name}.{pname} leaked a gradient during D step!"
    assert _weights_unchanged(s["G_A2B"], snap_ga), "G_A2B weights changed during D step!"
    assert _weights_unchanged(s["G_B2A"], snap_gb), "G_B2A weights changed during D step!"
    assert not _weights_unchanged(s["D_A"], snap_da), "D_A weights did not update!"
    assert not _weights_unchanged(s["D_B"], snap_db), "D_B weights did not update!"
    print("[PASS] Gradient-isolation check: D untouched in G step; G untouched in D step")


def test_overfit_tiny_batch(device):
    """4. Overfit test: cycle & identity losses drop sharply on a fixed 1-image pair."""
    torch.manual_seed(0)
    s = build_state(device)

    # Smooth synthetic summer-ish (warm) vs winter-ish (cool) 128x128 tensors in [-1, 1]
    y = torch.linspace(-1, 1, 128, device=device).view(1, 1, 128, 1).expand(1, 1, 128, 128)
    x = torch.linspace(-1, 1, 128, device=device).view(1, 1, 1, 128).expand(1, 1, 128, 128)
    real_a = torch.cat([0.5 * x, 0.7 * y, -0.5 * torch.ones_like(x)], dim=1)
    real_b = torch.cat([-0.4 * x, 0.2 * y, 0.8 * torch.ones_like(x)], dim=1)

    history = []
    for step in range(60):
        fake_a, fake_b, g_stats = train_step_G(
            s["G_A2B"], s["G_B2A"], s["D_A"], s["D_B"], s["opt_G"], real_a, real_b
        )
        d_stats = train_step_D(
            s["D_A"], s["D_B"], s["opt_D_A"], s["opt_D_B"],
            s["pool_A"], s["pool_B"], real_a, real_b, fake_a, fake_b,
        )
        history.append({**g_stats, **d_stats})

    first, last = history[0], history[-1]
    assert last["cyc"] < 0.35 * first["cyc"], f"Cycle loss didn't drop enough: {first['cyc']:.3f} -> {last['cyc']:.3f}"
    assert last["idt"] < 0.35 * first["idt"], f"Identity loss didn't drop enough: {first['idt']:.3f} -> {last['idt']:.3f}"
    print(
        f"[PASS] Overfit test (60 steps): "
        f"cyc {first['cyc']:.3f} -> {last['cyc']:.3f}, "
        f"idt {first['idt']:.3f} -> {last['idt']:.3f}, "
        f"G_adv {first['G_adv']:.3f} -> {last['G_adv']:.3f}, "
        f"D_A {first['D_A']:.3f} -> {last['D_A']:.3f}"
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Phase 4 local ML verification on {device}...\n")
    test_smoke(device)
    test_gradient_flow(device)
    test_gradient_isolation(device)
    test_overfit_tiny_batch(device)
    print("\nAll 4 Phase 4 checks PASSED!")
