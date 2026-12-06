#!/usr/bin/env python3
"""CPU checks for the native Ling packer (needs NumPy, no model download)."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ling_sycl_pack as pack
from ling_sycl_calibrate import inverse_factor


class NativePack(unittest.TestCase):
    def test_streaming_checksum_covers_payload_and_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            writer = pack.Writer(root, checksum=True)
            writer.write(pack.Spec("norm", (), 1, 3, 0), np.ones((1, 1, 3), np.float32))
            matrix = pack.Spec("expert", (), 16, 128, 4)
            writer.write_payload(matrix, bytes(pack.byte_count(matrix)))
            writer.publish()
            payload = (root / "weights.bin").read_bytes()
            manifest = (root / "weights.bin.sha256").read_text()
            self.assertEqual(manifest, hashlib.sha256(payload).hexdigest() + "  weights.bin\n")
            damaged = bytearray(payload)
            damaged[41] = 1
            self.assertNotEqual(manifest.split()[0], hashlib.sha256(damaged).hexdigest())

    def test_tile_words(self):
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                qmin = -1 << (bits - 1)
                weights = np.zeros((17, 129), np.float32)
                weights[16, 0] = qmin * 0.5
                weights[16, 1] = 0.5
                weights[16, 128] = qmin * 0.125
                words = pack.pack_matrix(weights, bits)
                mask = (1 << bits) - 1
                self.assertEqual(words.shape, (2, 2, 1 + 128 * bits // 32, 16))
                self.assertEqual(words[1, 0, 0, 0].view("<f4"), 0.5)
                self.assertEqual(words[1, 0, 1, 0], (qmin & mask) | (1 << bits))
                self.assertEqual(words[1, 1, 0, 0].view("<f4"), 0.125)
                self.assertEqual(words[1, 1, 1, 0], qmin & mask)
                self.assertFalse(words[0].any())
                self.assertFalse(words[1, :, :, 1:].any())

    def test_gptq_feedback(self):
        w = np.asarray([[-1, 0.26, 0.3]], dtype=np.float32)
        r = np.eye(3, dtype=np.float32)
        r[1, 2] = -1
        q, scales = pack.gptq(w, 2, r)
        np.testing.assert_array_equal(q[0, :3], [-2, 1, 0])
        np.testing.assert_array_equal(scales, [[0.5]])
        with self.assertRaises(ValueError):
            pack.gptq(w, 2, np.zeros_like(r))

    def test_activation_factor_is_upper_cholesky_of_damped_inverse(self):
        x = np.array([[2, 1, -1], [-1, 3, 2], [0, 1, 1]], dtype=np.float32)
        damp = 0.02
        r = inverse_factor(x, damp)
        h = x.T @ x / len(x)
        h += np.eye(x.shape[1], dtype=np.float32) * (damp * h.trace() / len(h))
        np.testing.assert_array_equal(r, np.triu(r))
        np.testing.assert_allclose(r.T @ r, np.linalg.inv(h), rtol=3e-6, atol=3e-6)

    def test_original_fp8_safetensor(self):
        tensors = {
            "example.weight": ("F8_E4M3", [2, 3], bytes((0x38, 0xB8, 0x00, 0x7E, 0x01, 0x40))),
            "example.weight_scale_inv": ("F32", [1, 1], struct.pack("<f", 0.25)),
            "example.a": ("BF16", [2], struct.pack("<HH", 0x3F80, 0xBF00)),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            body = bytearray()
            header = {}
            for name, (kind, shape, data) in tensors.items():
                header[name] = dict(dtype=kind, shape=shape, data_offsets=[len(body), len(body) + len(data)])
                body += data
            text = json.dumps(header).encode()
            (root / "model-1.safetensors").write_bytes(struct.pack("<Q", len(text)) + text + body)
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": dict.fromkeys(tensors, "model-1.safetensors")}))
            checkpoint = pack.Checkpoint(root)
            try:
                np.testing.assert_array_equal(checkpoint.tensor("example.weight"),
                                              [[0.25, -0.25, 0], [112, 2.0**-11, 0.5]])
                np.testing.assert_array_equal(checkpoint.tensor("example.a"), [1.0, -0.5])
            finally:
                checkpoint.close()

    def test_ling_shapes(self):
        schema = {s.name: s for s in pack.specs()}
        self.assertEqual(schema["l.0.attn.g"].rows, 4096)
        self.assertEqual(schema["l.5.attn.g"].rows, 32)
        self.assertEqual(schema["l.5.attn.wk"].matrices, 32)
        self.assertEqual(schema["l.41.e.511.d"].cols, 768)
        self.assertEqual(sum(".e." in name for name in schema), 40 * 512 * 3)


if __name__ == "__main__":
    unittest.main()
