"""CPU-only regression tests for the Quark PTPC-FP8 (W8A8 FP8) MLA attention fix.

These guard the hardware-independent pieces of the fix that enables loading and
running MLA models (e.g. GlmMoeDsaForCausalLM) with Quark-quantized PTPC FP8
attention on ROCm/gfx95.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.layers.quantization.fp8_utils import (
    _apply_fallback_scaled_mm,
    channel_quant_to_tensor_quant,
)
from sglang.test.test_utils import CustomTestCase


class TestChannelQuantToTensorQuantBroadcast(CustomTestCase):
    """Regression for the 1D per-channel scale failing to broadcast against a 2D
    weight.
    """

    def test_2d_weight_1d_scale_broadcasts_per_output_channel(self):
        n, k = 8, 4
        weight = torch.ones(n, k, dtype=torch.float8_e4m3fn)
        # Distinct per-channel scales so a wrong-axis broadcast would be visible.
        scale = torch.arange(1, n + 1, dtype=torch.float32)

        q_tensor, tensor_scale = channel_quant_to_tensor_quant(weight, scale)

        # Round-trip: dequantized tensor must equal weight * per-row scale. The
        # requant to a single tensor-wide FP8 scale is lossy, so tolerance is
        # loose — a wrong-axis broadcast would be off by whole factors (>>10%).
        dq = q_tensor.to(torch.float32) * tensor_scale
        expected = torch.ones(n, k, dtype=torch.float32) * scale.unsqueeze(-1)
        torch.testing.assert_close(dq, expected, rtol=0.1, atol=0.5)

    def test_mismatched_n_k_would_fail_without_unsqueeze(self):
        # N != K: the pre-fix ``weight * scale`` raises; the fix must not.
        n, k = 6, 3
        weight = torch.ones(n, k, dtype=torch.float8_e4m3fn)
        scale = torch.arange(1, n + 1, dtype=torch.float32)

        q_tensor, tensor_scale = channel_quant_to_tensor_quant(weight, scale)

        self.assertEqual(q_tensor.shape, torch.Size([n, k]))


class TestFallbackScaledMM(CustomTestCase):
    def test_scale_layouts_and_batched_inputs(self):
        """Per-channel scales come as [N, 1] from a checkpoint and as [1, N] from
        online quantization; x_scale is [M] or [M, 1] over the flattened tokens."""
        n, k = 32, 16
        gen = torch.Generator().manual_seed(0)
        weight = torch.randint(-4, 5, (k, n), generator=gen).float()
        weight_scale = torch.arange(1, n + 1, dtype=torch.float32)
        # 32 tokens equal the output width, where a wrong axis still broadcasts.
        for lead in ((1,), (3,), (32,), (2, 1), (2, 3)):
            x = torch.randint(-4, 5, (*lead, k), generator=gen).float()
            tokens = x.shape[:-1].numel()
            x_scale = torch.arange(1, tokens + 1, dtype=torch.float32)
            expected = (x * x_scale.view(*lead, 1)) @ (weight * weight_scale)
            for scale_shape, x_scale_shape in (
                ((n, 1), (tokens, 1)),
                ((1, n), (tokens, 1)),
                ((n, 1), (tokens,)),
            ):
                with self.subTest(
                    lead=lead, scale_shape=scale_shape, x_scale_shape=x_scale_shape
                ):
                    out = _apply_fallback_scaled_mm(
                        x.view(-1, k).to(torch.float8_e4m3fn),
                        weight.to(torch.float8_e4m3fn),
                        x_scale.view(x_scale_shape),
                        weight_scale.view(scale_shape),
                        (tokens, k),
                        [*lead, n],
                        None,
                        torch.float32,
                    )
                    torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()
