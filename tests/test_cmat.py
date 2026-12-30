"""Each test proves one part of CMAT does what it claims."""
import unittest

import torch

from baseline import GPTModel, find_parameter_matched_baseline_config
from model import (CMATBlock, CMATModel, LocalCausalAttention, MemoryCompressor,
                   build_local_causal_mask, make_cmat_config)


def tiny_config(vocab_size=64, use_memory=True, use_gate=True):
    cfg = make_cmat_config(vocab_size, use_memory=use_memory, use_gate=use_gate)
    cfg.update(context_length=16, chunk_size=4, window_size=4, emb_dim=32,
               n_heads=4, n_layers=2, num_memory_tokens=2, dropout=0.0)
    return cfg


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def two_inputs(changed):
    """A model and two inputs that differ only at position `changed`."""
    torch.manual_seed(0)
    model = CMATModel(tiny_config()).eval()
    a = torch.randint(0, 64, (1, 16))
    b = a.clone()
    b[:, changed] = (b[:, changed] + 1) % 64
    return model, a, b


class CMATTests(unittest.TestCase):
    def test_local_mask_blocks_future_and_far_tokens(self):
        mask = build_local_causal_mask(6, window_size=3, device=torch.device("cpu"))
        self.assertFalse(mask[2, 3].item())  # future
        self.assertTrue(mask[3, 1].item())   # inside window
        self.assertFalse(mask[3, 0].item())  # too far back

    def test_shapes(self):
        cfg = tiny_config()
        x = torch.randn(2, 4, 32)
        self.assertEqual(LocalCausalAttention(cfg)(x).shape, x.shape)
        memory = MemoryCompressor(cfg)(x)
        self.assertEqual(memory.shape, (2, 2, 32))  # 4 tokens -> 2 memory vectors
        out, new_memory = CMATBlock(cfg)(x, memory)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(new_memory.shape, (2, 2, 32))
        self.assertEqual(CMATModel(cfg)(torch.randint(0, 64, (2, 16))).shape, (2, 16, 64))

    def test_no_future_leak(self):
        model, a, b = two_inputs(changed=10)
        with torch.no_grad():
            self.assertTrue(torch.allclose(model(a)[:, :10], model(b)[:, :10], atol=1e-5))

    def test_memory_carries_old_chunks_forward(self):
        # Token 0 is in chunk 1. Only memory can carry it to the last chunk.
        model, a, b = two_inputs(changed=0)
        with torch.no_grad():
            self.assertFalse(torch.equal(model(a)[:, -1], model(b)[:, -1]))
            model.ignore_memory = True
            self.assertTrue(torch.allclose(model(a)[:, -1], model(b)[:, -1]))

    def test_every_part_receives_gradient(self):
        torch.manual_seed(0)
        model = CMATModel(tiny_config())
        model(torch.randint(0, 64, (2, 16))).sum().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)

    def test_local_only_has_no_memory_parameters(self):
        full = CMATModel(tiny_config())
        local = CMATModel(tiny_config(use_memory=False, use_gate=False))
        names = [name for name, _ in local.named_parameters()]
        self.assertFalse(any("memory_" in n or "gated_fusion" in n for n in names))
        self.assertLess(count_parameters(local), count_parameters(full))

    def test_parameter_matched_baseline_total(self):
        cfg = tiny_config(vocab_size=128)
        target = count_parameters(CMATModel(cfg))
        base = find_parameter_matched_baseline_config(cfg, target_params=target, max_emb_dim=128)
        self.assertLess(abs(count_parameters(GPTModel(base)) - target) / target, 0.05)


if __name__ == "__main__":
    unittest.main()
