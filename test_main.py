import unittest

import numpy as np
from PIL import Image

from main import frame_scores, make_views


class SmallObjectTests(unittest.TestCase):
    def test_small_object_gets_larger_in_a_crop(self):
        frame = Image.new("RGB", (1920, 1080))
        frame.paste((255, 0, 0), (100, 100, 160, 160))  # small red object

        def share(img):
            a = np.asarray(img)
            return ((a[..., 0] == 255) & (a[..., 1] == 0)).mean()

        views = make_views(frame)
        self.assertEqual(len(views), 5)
        self.assertGreater(share(views[1]), 2 * share(views[0]))

    def test_frame_uses_its_best_view(self):
        vectors = np.zeros((2, 5, 2))
        vectors[1, 3] = [1, 0]
        scores = frame_scores(vectors, np.array([1.0, 0.0]))
        self.assertEqual(int(scores.argmax()), 1)


if __name__ == "__main__":
    unittest.main()
