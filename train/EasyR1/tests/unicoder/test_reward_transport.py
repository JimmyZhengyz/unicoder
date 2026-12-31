"""CPU-only checks for the optional reward fast path and group diagnostics."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image


def load_module(path):
    target = Path(__file__).resolve().parents[2] / path
    spec = importlib.util.spec_from_file_location(target.stem, target)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ipc = load_module("examples/reward_function/clip_transport.py")
rg = load_module("verl/trainer/reference_guidance.py")


class TestRGB(unittest.TestCase):
    def test_round_trip_identity_order_and_cleanup(self):
        a = Image.new("RGB", (33, 12), (31, 21, 20))
        b = Image.new("RGBA", (22, 9), (255, 83, 165, 0))
        c = Image.new("L", (14, 8), 47)
        pairs = [(a, b), (c, b), (a, a)]
        with tempfile.TemporaryDirectory() as d, patch.object(ipc, "_ROOT", Path(d)):
            with patch.object(ipc.shutil, "disk_usage") as usage:
                usage.return_value.free = 1 << 32
                with ipc.shared_rgb(pairs) as message:
                    folder = Path(d) / message["directory"]
                    self.assertEqual(len(message["sizes"]), 3)
                    restored = ipc.read_shared_rgb(json.loads(json.dumps(message)))
                    for old, new in zip(pairs, restored):
                        for x, y in zip(old, new):
                            self.assertEqual((x.size, x.convert("RGB").tobytes()), (y.size, y.tobytes()))
                    (folder / "pixels").write_bytes(b"short")
                    with self.assertRaises(ValueError):
                        ipc.read_shared_rgb(message)
                self.assertFalse(folder.exists())
                usage.return_value.free = 0
                with ipc.shared_rgb(pairs) as batch:
                    self.assertIsNone(batch)

    def test_invalid_directory(self):
        with self.assertRaises(ValueError):
            ipc.read_shared_rgb({"directory": "../"})


class TestReferenceStats(unittest.TestCase):
    def test_reference_counts(self):
        scores = torch.tensor([[0.0, 0.0], [0.2, 0.9]])
        saved = scores.clone()
        lengths = torch.tensor([5, 3, 2, 2])
        mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [1, 1, 0, 0, 0]])
        fields = (scores, [0, 0, 1, 1], lengths, torch.tensor([1, 0, 0, 0]), mask)
        answers = [chr(96) * 3 + k + "\n" for k in ("svg", "svg", "html", "html")]
        report = rg.summarize_reference_groups(*fields, answers)
        self.assertTrue(torch.equal(scores, saved))
        for name, target in {"svg_rescued_all_failed": 1, "svg_zero_std_before": 1, "web_injected": 0,
                             "svg_hit_cap_before": 0.5, "svg_replaced_tokens": 5, "svg_injected_tokens": 2}.items():
            self.assertEqual(report["reference_guidance/" + name], target)
        with self.assertRaises(ValueError):
            rg.summarize_reference_groups(*fields, answers[::-1][1:] + answers[:1])


if __name__ == "__main__":
    unittest.main()
