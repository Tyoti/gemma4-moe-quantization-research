"""CPU fixtures for the Phase 9 Q8_1 simulator and Phase 9F suffix replay."""
import torch
import torch.nn.functional as F


class _Q8IdentityBackward(torch.autograd.Function):
    """Keep the quantized forward tensor verbatim and pass its gradient to x."""

    @staticmethod
    def forward(ctx, quantized, x):
        return quantized

    @staticmethod
    def backward(ctx, grad):
        return None, grad


def sim_q8_1(x, *, identity_ste=False):
    """Simulate dequantized Q8_1 values in 32-element blocks on the last axis."""
    cols = x.shape[-1]
    if cols % 32:
        raise ValueError("Q8_1 needs rows divisible into 32-element blocks")
    source = x.detach() if identity_ste else x
    xb = source.reshape(-1, cols // 32, 32).float()
    amax = xb.abs().amax(dim=-1, keepdim=True)
    d = (amax / 127.0).half().float()
    safe_d = torch.where(d > 0, d, torch.ones_like(d))
    q = torch.clamp(torch.round(xb / safe_d), -127.0, 127.0)
    yq = (q * d).reshape(x.shape)
    return _Q8IdentityBackward.apply(yq, x) if identity_ste else yq


def _q8_fixture():
    x = torch.arange(1, 65, device="cpu", dtype=torch.float32).requires_grad_()
    upstream = torch.linspace(0.5, 1.5, x.numel(), device="cpu")
    legacy = sim_q8_1(x)
    ste = sim_q8_1(x, identity_ste=True)
    torch.testing.assert_close(legacy, ste, rtol=0, atol=0)
    (legacy_grad,) = torch.autograd.grad(legacy, x, upstream)
    (ste_grad,) = torch.autograd.grad(ste, x, upstream)
    assert torch.nonzero(legacy_grad).flatten().tolist() == [31, 63]
    torch.testing.assert_close(ste_grad, upstream, rtol=0, atol=0)
    print("PASS: Q8_1 equal forward, legacy max-scale backward and identity STE")


def chained_vjp(residual, blocks, loss):
    """Store detached boundaries, then recompute one deterministic block at a time."""
    with torch.no_grad():
        boundaries = [residual.detach().clone()]
        for block in blocks:
            boundaries.append(block(boundaries[-1]))
    with torch.enable_grad():
        leaf = boundaries[-1].requires_grad_(True)
        value = loss(leaf)
        (grad,) = torch.autograd.grad(value, leaf)
        for block, boundary in zip(reversed(blocks), reversed(boundaries[:-1])):
            leaf = boundary.requires_grad_(True)
            (grad,) = torch.autograd.grad(block(leaf), leaf, grad)
    return value.detach(), grad


def _suffix_fixture():
    rng = torch.Generator(device="cpu").manual_seed(9)
    weights = torch.randn(2, 4, 4, generator=rng, device="cpu") / 4
    head = torch.randn(4, 5, generator=rng, device="cpu") / 4
    targets = torch.tensor([1, 3], device="cpu")
    x = torch.randn(2, 4, generator=rng, device="cpu").requires_grad_()

    def block_0(z):
        return z + (z @ weights[0]).tanh()

    def block_1(z):
        return z + F.gelu(z @ weights[1])

    def loss(z):
        return F.cross_entropy(z @ head, targets)

    full = loss(block_1(block_0(x)))
    (reference,) = torch.autograd.grad(full, x)
    value, grad = chained_vjp(x, (block_0, block_1), loss)
    torch.testing.assert_close(value, full, rtol=0, atol=0)
    torch.testing.assert_close(grad, reference, rtol=0, atol=0)
    assert torch.count_nonzero(reference) == reference.numel()
    print(f"PASS: two-block FP32 suffix VJP (max_abs_diff={(grad - reference).abs().max().item():g})")


if __name__ == "__main__":
    _q8_fixture()
    _suffix_fixture()
