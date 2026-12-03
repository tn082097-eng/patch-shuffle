"""Run with: python3 -m unittest -v test_patch_shuffle"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import patch_shuffle as ps


def noise(h, w, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    shape = (h, w, channels) if channels else (h, w)
    return rng.integers(0, 256, shape, dtype=np.uint8)


class TestCore(unittest.TestCase):
    def test_grid_covers_every_pixel_once(self):
        for h, w, p in [(1024, 1536, 64), (101, 77, 16), (5, 5, 8), (64, 63, 32)]:
            cover = np.zeros((h, w), int)
            for y, x, th, tw in ps.tile_grid(h, w, p):
                cover[y:y + th, x:x + tw] += 1
            self.assertTrue(np.all(cover == 1), (h, w, p))

    def test_derangement_has_no_fixed_points(self):
        rng = np.random.default_rng(1)
        for n in range(2, 60):
            d = ps.random_derangement(n, rng)
            self.assertEqual(sorted(d), list(range(n)))
            self.assertFalse(np.any(d == np.arange(n)))

    def test_round_trip_non_divisible(self):
        for h, w, p in [(101, 77, 8), (101, 77, 16), (130, 200, 32), (65, 129, 64)]:
            px = noise(h, w)
            out, tiles, perm = ps.shuffle_pixels(px, p, 12345)
            self.assertEqual(out.shape, px.shape)
            self.assertFalse(np.array_equal(out, px))
            self.assertTrue(np.array_equal(ps.invert_permutation(out, tiles, perm), px))
            # A patch may stay put only if no other patch shares its shape.
            shapes = [(th, tw) for _, _, th, tw in tiles]
            fixed = np.flatnonzero(perm == np.arange(len(perm)))
            for i in fixed:
                self.assertEqual(shapes.count(shapes[i]), 1, (h, w, p, tiles[i]))

    def test_divisible_image_is_full_derangement(self):
        out, tiles, perm = ps.shuffle_pixels(noise(128, 192), 16, 12345)
        self.assertFalse(np.any(perm == np.arange(len(perm))))

    def test_deterministic_and_seed_sensitive(self):
        px = noise(96, 96)
        a, _, pa = ps.shuffle_pixels(px, 8, 12345)
        b, _, pb = ps.shuffle_pixels(px, 8, 12345)
        _, _, pc = ps.shuffle_pixels(px, 8, 54321)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(np.array_equal(pa, pb))
        self.assertFalse(np.array_equal(pa, pc))

    def test_modes_preserved(self):
        for mode, px in [("L", noise(40, 50, 0)), ("RGBA", noise(40, 50, 4))]:
            out, tiles, perm = ps.shuffle_pixels(px, 8, 7)
            self.assertEqual(out.dtype, px.dtype)
            self.assertTrue(np.array_equal(ps.invert_permutation(out, tiles, perm), px))


class TestFiles(unittest.TestCase):
    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "in.png"
            Image.fromarray(noise(70, 90)).save(src)
            before = src.read_bytes()
            rc = ps.main(["shuffle", str(src), "--out", str(d / "out"), "--sizes", "8", "32"])
            self.assertEqual(rc, 0)
            self.assertEqual(src.read_bytes(), before)
            shuffled = d / "out" / "in_p32_s12345.png"
            perm = d / "out" / "in_p32_s12345.perm.json"
            self.assertTrue((d / "out" / "in_s12345_comparison.png").exists())
            rc = ps.main(["unshuffle", str(shuffled), str(perm), "-o", str(d / "back.png")])
            self.assertEqual(rc, 0)
            self.assertTrue(np.array_equal(np.asarray(Image.open(d / "back.png")),
                                           np.asarray(Image.open(src))))


if __name__ == "__main__":
    unittest.main()
