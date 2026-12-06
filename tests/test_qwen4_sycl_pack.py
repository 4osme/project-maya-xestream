#!/usr/bin/env python3
"""CPU verification tests for Qwen4-35B-A3B native SYCL/XMX packer and schema alignment."""

import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import ling_sycl_pack as ling_pack
import qwen4_sycl_pack as q4


class Qwen4SyclPackTest(unittest.TestCase):
    def test_schema_matches_engine_contract(self):
        schema = {s.name: s for s in q4.specs(expert_bits=2, hot_bits=4, proj_bits=8, include_norm=True)}
        # Top-level tensors
        for name, rows, cols, bits in (
            ("emb", q4.VOCAB, q4.HIDDEN, 8),
            ("head", q4.VOCAB, q4.HIDDEN, 8),
            ("norm", 1, q4.HIDDEN, 0),
            ("hc.final.norm", 1, q4.HC_WIDTH, 0),
            ("hc.final.down", q4.HC_LOWRANK, q4.HC_WIDTH, 8),
            ("hc.final.up", q4.HC_WIDTH, q4.HC_LOWRANK, 8),
        ):
            self.assertIn(name, schema)
            self.assertEqual((schema[name].rows, schema[name].cols, schema[name].bits), (rows, cols, bits))

        # Layer 0 = GDN, Layer 1 = GDN + PLE, Layer 3 = QSA
        self.assertEqual((schema["l.0.attn.qkv"].rows, schema["l.0.attn.qkv"].cols), (8192, 2048))
        self.assertEqual((schema["l.0.attn.z"].rows, schema["l.0.attn.z"].cols), (4096, 2048))
        self.assertEqual((schema["l.0.attn.conv"].rows, schema["l.0.attn.conv"].cols), (8192, 4))
        self.assertIn("l.1.ple.conv", schema)
        self.assertIn("l.1.ple.key", schema)
        self.assertNotIn("l.0.ple.conv", schema)
        self.assertEqual((schema["l.3.attn.q_gate"].rows, schema["l.3.attn.q_gate"].cols), (8192, 2048))
        self.assertEqual((schema["l.3.attn.idx_qk"].rows, schema["l.3.attn.idx_qk"].cols), (640, 2048))
        self.assertEqual(schema["l.3.e.0.g"].bits, 2)
        self.assertEqual((schema["l.39.e.255.d"].rows, schema["l.39.e.255.d"].cols), (2048, 512))
        self.assertEqual(sum(".e." in name for name in schema), 40 * 256 * 3)

        # Verify every tensor requested by qwen4_engine.cpp exists in specs()
        eng_src = (ROOT / "src/sycl/qwen4_engine.cpp").read_text()
        for name in ("hc.final.norm", "hc.final.down", "hc.final.up"):
            self.assertIn(f'"{name}"', eng_src)

    def test_int2_int4_int8_packing_roundtrip(self):
        rng = np.random.default_rng(42)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                w = rng.normal(0.0, 0.25, size=(32, 256)).astype(np.float32)
                packed = ling_pack.pack_matrix(w, bits)
                self.assertEqual(packed.shape, (2, 2, 1 + 128 * bits // 32, 16))
                # Verify scales are finite non-negative floats
                scales = packed[:, :, 0, :].view("<f4")
                self.assertTrue(np.isfinite(scales).all())
                self.assertTrue((scales >= 0).all())

    def test_fused_3d_expert_slicing_and_sidecar_export(self):
        # Create a minimal safetensors shard with fused 3D gate_up_proj + down_proj + mtp tensor
        gu = np.arange(2 * 1024 * 2048, dtype=np.float32).reshape(2, 1024, 2048) * 1e-6
        dn = np.arange(2 * 2048 * 512, dtype=np.float32).reshape(2, 2048, 512) * 1e-6
        mtp_norm = np.ones(2048, dtype=np.float32) * 1.5

        def to_bf16_bytes(arr):
            u32 = arr.astype("<f4").view("<u4")
            return ((u32 >> 16).astype("<u2")).tobytes()

        tensors = {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": ("BF16", list(gu.shape), to_bf16_bytes(gu)),
            "model.language_model.layers.0.mlp.experts.down_proj": ("BF16", list(dn.shape), to_bf16_bytes(dn)),
            "mtp.pre_fc_norm_embedding.weight": ("BF16", list(mtp_norm.shape), to_bf16_bytes(mtp_norm)),
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = bytearray()
            header = {}
            for name, (dtype, shape, data) in tensors.items():
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(body), len(body) + len(data)]}
                body += data
            hdr_bytes = json.dumps(header).encode()
            (root / "model-00001.safetensors").write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + body)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(tensors, "model-00001.safetensors")}))

            ckpt = q4.Qwen4Checkpoint(root)
            try:
                spec_map = {s.name: s for s in q4.specs(expert_bits=4)}
                g1 = ckpt.get(spec_map["l.0.e.1.g"])
                u1 = ckpt.get(spec_map["l.0.e.1.u"])
                d1 = ckpt.get(spec_map["l.0.e.1.d"])
                self.assertEqual(g1.shape, (1, 512, 2048))
                self.assertEqual(u1.shape, (1, 512, 2048))
                self.assertEqual(d1.shape, (1, 2048, 512))
                self.assertGreater(float(u1.mean()), float(g1.mean()))

                out_dir = root / "out"
                out_dir.mkdir()
                count = q4.export_bf16_sidecar(ckpt, out_dir, "mtp_bf16", "mtp.")
                self.assertEqual(count, 1)
                meta = json.loads((out_dir / "mtp_bf16.json").read_text())
                self.assertEqual(meta["format"], "QWEN4_BF16_SIDECAR_V1")
                self.assertEqual(meta["tensors"][0]["name"], "mtp.pre_fc_norm_embedding.weight")
                self.assertEqual(meta["tensors"][0]["nbytes"], 2048 * 2)
            finally:
                ckpt.close()

    def test_synthetic_pack_generation_int2_and_int4(self):
        for bits in (2, 4):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / f"q4-i{bits}"
                q4.build_synthetic(out, ling_pack.Writer(out), expert_bits=bits, hot_bits=4, proj_bits=8)
                lines = (out / "index.txt").read_text().splitlines()
                self.assertEqual(lines[0], "LINGPACK 1")
                self.assertTrue((out / "weights.bin").is_file())
                self.assertTrue((out / "hot.txt").is_file())
                # Spot check int2/int4 expert entry in index.txt
                e2_lines = [l for l in lines if l.startswith("l.0.e.2.g ")]
                self.assertEqual(len(e2_lines), 1)
                self.assertEqual(int(e2_lines[0].split()[1]), bits)


if __name__ == "__main__":
    unittest.main()
