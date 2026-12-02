import unittest

import numpy as np
from PIL import Image

from core.model import IMG_SIZE, LABELS, predict, preprocess

try:
    import tensorflow  # noqa: F401
    HAS_TF = True
except ImportError:
    HAS_TF = False


class FakeModel:
    def predict(self, x, verbose=0):
        return np.array([[0.05, 0.10, 0.60, 0.15, 0.10]])


class PreprocessTests(unittest.TestCase):
    def test_shape_and_rgb(self):
        arr = preprocess(Image.new("L", (500, 300)))
        self.assertEqual(arr.shape, (1, IMG_SIZE, IMG_SIZE, 3))

    def test_five_grades(self):
        self.assertEqual(len(LABELS), 5)


class PredictTests(unittest.TestCase):
    def test_returns_highest_grade(self):
        result = predict(FakeModel(), Image.new("RGB", (100, 100)))
        self.assertEqual(result["grade"], 2)
        self.assertEqual(result["label"], "Moderate")
        self.assertAlmostEqual(result["confidence"], 0.60)
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0)


@unittest.skipUnless(HAS_TF, "TensorFlow not installed")
class ModelTests(unittest.TestCase):
    def test_output_has_five_classes(self):
        from core.model import build_model
        model = build_model(weights=None)
        out = model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32), verbose=0)
        self.assertEqual(out.shape, (1, 5))


if __name__ == "__main__":
    unittest.main()
