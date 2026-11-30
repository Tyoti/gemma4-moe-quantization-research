"""Text-GGUF bit accounting and split-half padding (Phase 10A and Phase 7)."""
from math import prod

import numpy as np

ORIGINAL_TEXT_ELEMENTS = 25_233_142_046
BLOCK_LAYOUT = {"Q4_0": (32, 18), "Q2_K": (256, 84), "Q3_K": (256, 110)}


def tensor_bytes(shape, quant_type):
    """Use NumPy axis order, with the quantized row width last."""
    block_width, block_bytes = BLOCK_LAYOUT[quant_type]
    if not shape or any(size <= 0 for size in shape) or shape[-1] % block_width:
        raise ValueError(f"Row shape {shape} does not fit {quant_type} blocks")
    return prod(shape[:-1]) * (shape[-1] // block_width) * block_bytes


def orig_bpw(payload_bytes):
    return 8 * payload_bytes / ORIGINAL_TEXT_ELEMENTS


def pad_gate_up_split_half(weight, orig_nff=704, pad_nff=768):
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or weight.shape[0] != 2 * orig_nff or not 0 < orig_nff <= pad_nff:
        raise ValueError("Expected one expert's two gate/up halves")
    padded = np.zeros((2 * pad_nff, weight.shape[1]), dtype=np.float32)
    padded[:orig_nff] = weight[:orig_nff]
    padded[pad_nff:pad_nff + orig_nff] = weight[orig_nff:]
    return padded


def pad_down_tail(weight, orig_nff=704, pad_nff=768):
    weight = np.asarray(weight, dtype=np.float32)
    if weight.ndim != 2 or weight.shape[1] != orig_nff or not 0 < orig_nff <= pad_nff:
        raise ValueError("Expected one expert's down projection")
    padded = np.zeros((weight.shape[0], pad_nff), dtype=np.float32)
    padded[:, :orig_nff] = weight
    return padded


if __name__ == "__main__":
    shape = (128, 1408, 2816)
    assert tensor_bytes(shape, "Q3_K") - tensor_bytes(shape, "Q2_K") == 51_544_064
    assert (704 % 256, 768 % 256) == (192, 0)
    assert round(orig_bpw(11_439_029_368), 6) == 3.626668

    # Keep the real expert width and use a small hidden width.
    gate_up = np.arange(1408 * 3, dtype=np.float32).reshape(1408, 3) / 4096
    down = np.arange(3 * 704, dtype=np.float32).reshape(3, 704) / 4096
    gate, up = np.split(gate_up, 2)
    padded_gate, padded_up = np.split(pad_gate_up_split_half(gate_up), 2)
    padded_down = pad_down_tail(down)
    for original, padded in ((gate, padded_gate), (up, padded_up)):
        np.testing.assert_array_equal(padded[:704], original)
        assert not np.any(padded[704:])
    np.testing.assert_array_equal(padded_down[:, :704], down)
    assert not np.any(padded_down[:, 704:])

    # Compare a deterministic gated projection before and after padding.
    x = np.array([0.2, -0.3, 0.5], dtype=np.float32)
    np.testing.assert_allclose(
        padded_down @ (np.tanh(padded_gate @ x) * (padded_up @ x)),
        down @ (np.tanh(gate @ x) * (up @ x)),
        rtol=1e-6,
    )
    print("PASS: block sizes, orig_bpw, split-half layout and padded projection")
