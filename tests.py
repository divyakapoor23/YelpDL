import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
import torch

from data import pair, split, check_overlap
from models import MODES, Classifier, encode, vocabulary
from evaluation import gap_table


class PipelineTests(unittest.TestCase):
    def test_disjoint(self):
        frame = pd.DataFrame(
            dict(
                business_id=[i // 3 for i in range(300)],
                review_id=range(300),
                photo_id=range(300),
            )
        )
        parts = split(frame, 42)
        self.assertEqual(sum(map(len, parts.values())), len(frame))
        for col in frame:
            for a, b in [
                ("train", "validation"),
                ("train", "test"),
                ("validation", "test"),
            ]:
                self.assertTrue(set(parts[a][col]).isdisjoint(parts[b][col]))
                bad = {name: df.copy() for name, df in parts.items()}
                bad[a].loc[bad[a].index[0], col] = bad[b][col].iloc[0]
                with self.assertRaisesRegex(ValueError, col):
                    check_overlap(bad)

    def test_pairs(self):
        reviews = pd.DataFrame(dict(business_id=[1] * 20, review_id=range(20)))
        photos = pd.DataFrame(dict(business_id=[1] * 10, photo_id=range(10)))
        frame = pair(reviews, photos, 5, 42)
        self.assertEqual(len(frame), 5)
        self.assertTrue(frame.photo_id.is_unique and frame.review_id.is_unique)

    def test_forward(self):
        for mode in MODES:
            model = Classifier(mode, 8, 3, 5).eval()
            out = model(
                torch.rand(3, 512), torch.tensor([[1, 3, 0]] * 3), torch.arange(3)
            )
            self.assertEqual(out["sentiment"].shape, (3,))
            if mode in MODES[2:]:
                self.assertEqual(out["category"].shape, (3, 5))
                self.assertEqual(out["rating"].shape, (3,))
                self.assertTrue(torch.all(out["attention"][:, -1] == 0))

    def test_unknown(self):
        vocab = vocabulary(["Good food"])
        self.assertEqual(encode("GOOD new", vocab)[:3], [2, 1, 0])

    def test_gate(self):
        frame = pd.DataFrame(index=range(3))
        result = gap_table(
            frame, {MODES[0]: [[0.9, 0.6, 0.1]], MODES[1]: [[0.1, 0.1, 0.6]]}, 0.8
        )
        self.assertEqual(result.eligible.tolist(), [True, False, False])


class LoaderTests(unittest.TestCase):
    def test_published_tables(self):
        from app import load_tables

        tables = load_tables()
        self.assertEqual(
            set(tables["ablation_results"].model),
            {*MODES, "Majority", "TF-IDF + logistic"},
        )
        self.assertEqual(tables["gap"].pairs.iloc[0], tables["gap_region"].pairs.sum())

    def test_local_and_remote_checkpoint(self):
        import app
        import io
        import hashlib
        import os

        with TemporaryDirectory() as temp:
            file = Path(temp) / "app.pt"
            digest = hashlib.sha256(b"bundle").hexdigest()
            settings = dict(
                YELP_CHECKPOINT=str(file),
                YELP_HF_REPO="org/repo",
                YELP_MODEL_SHA256=digest,
            )
            with patch.dict(os.environ, settings), patch.object(
                Path, "home", return_value=Path(temp)
            ), patch.object(
                app, "urlopen", return_value=io.BytesIO(b"bundle")
            ) as download:
                self.assertEqual(app.checkpoint().read_bytes(), b"bundle")
                self.assertEqual(app.checkpoint().read_bytes(), b"bundle")
                download.assert_called_once_with(
                    "https://huggingface.co/org/repo/resolve/main/app.pt", timeout=60
                )
                file.write_bytes(b"local")
                self.assertEqual(app.checkpoint(), file)
