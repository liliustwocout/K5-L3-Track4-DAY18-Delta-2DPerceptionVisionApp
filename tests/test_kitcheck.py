"""Unit and integration tests for KitCheck data splits, inference, rules, and web API."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import annotate, evaluate_tray, parse_recipe  # noqa: E402
from dataset import rows  # noqa: E402
from model import BASELINE_MODEL, DEFAULT_MODEL, load_model, read_tray  # noqa: E402
from web import create_app  # noqa: E402


class KitCheckTests(unittest.TestCase):
    def test_splits_have_zero_source_overlap(self):
        split_sources = {
            split: {source for _, source, _ in rows(ROOT / "dataset", split)}
            for split in ("train", "val", "test")
        }
        self.assertEqual(len(split_sources["train"]), 16)
        self.assertEqual(len(split_sources["val"]), 5)
        self.assertEqual(len(split_sources["test"]), 4)
        self.assertFalse(split_sources["train"] & split_sources["val"])
        self.assertFalse(split_sources["train"] & split_sources["test"])
        self.assertFalse(split_sources["val"] & split_sources["test"])

    def test_parse_recipe_validation(self):
        self.assertEqual(parse_recipe("washer=2,nut=1,bolt=3"), {"washer": 2, "nut": 1, "bolt": 3})
        self.assertIsNone(parse_recipe(None))
        with self.assertRaises(ValueError):
            parse_recipe("washer=2,nut=2,bolt=1")
        with self.assertRaises(ValueError):
            parse_recipe("screw=6")
        with self.assertRaises(ValueError):
            parse_recipe("washer=-1,nut=4,bolt=3")

    def test_cli_evaluation_and_annotation_on_val_samples(self):
        if not DEFAULT_MODEL.exists():
            self.skipTest("Model checkpoint not trained yet")
        ckpt = load_model(DEFAULT_MODEL)

        full_img = read_tray(ROOT / "dataset/val/session-203-00.jpg")
        res_full = evaluate_tray(full_img, ckpt)
        self.assertEqual(res_full["status"], "ready")
        self.assertEqual(res_full["missing_slots"], [])
        self.assertEqual(sum(res_full["counts"].values()), 6)
        annotated = annotate(full_img, res_full)
        self.assertEqual(annotated.size, (816, 722))

        short_img = read_tray(ROOT / "dataset/val/session-203-03.jpg")
        res_short = evaluate_tray(short_img, ckpt)
        self.assertEqual(res_short["status"], "refill")
        self.assertIn("B3", res_short["missing_slots"])

        mismatch_res = evaluate_tray(full_img, ckpt, recipe={"washer": 6, "nut": 0, "bolt": 0})
        self.assertEqual(mismatch_res["status"], "mismatch")

    def test_baseline_checkpoint_still_loads(self):
        if not BASELINE_MODEL.exists():
            self.skipTest("Baseline checkpoint not trained yet")
        ckpt = load_model(BASELINE_MODEL)
        img = read_tray(ROOT / "dataset/val/session-203-03.jpg")
        res = evaluate_tray(img, ckpt)
        self.assertIn("B3", res["missing_slots"])

    def test_web_app_endpoints(self):
        if not DEFAULT_MODEL.exists():
            self.skipTest("Model checkpoint not trained yet")
        client = TestClient(create_app(DEFAULT_MODEL))
        home = client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("KitCheck", home.text)

        samples = client.get("/api/samples")
        self.assertEqual(samples.status_code, 200)
        self.assertGreaterEqual(len(samples.json()), 2)

        resp = client.post(
            "/api/inspect",
            data={"sample_path": "dataset/val/session-203-03.jpg"},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["status"], "refill")
        self.assertTrue(payload["annotated_image"].startswith("data:image/png;base64,"))
