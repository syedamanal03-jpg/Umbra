import os
import tempfile
from turtle import st
from turtle import st
import unittest

import numpy as np
from PIL import Image

import umbra as um


def make_cover(path, w=256, h=256, alpha=False, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack([x * 255 // w, y * 255 // h, (x + y) * 255 // (w + h)], axis=-1).astype(np.int16)
    base += rng.integers(-6, 7, size=base.shape)
    arr = np.clip(base, 0, 255).astype(np.uint8)
    if alpha:
        arr = np.dstack([arr, np.full((h, w), 200, np.uint8)])
    Image.fromarray(arr, "RGBA" if alpha else "RGB").save(path)


class StegoTests(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.cover = os.path.join(self.d.name, "cover.png")
        self.out = os.path.join(self.d.name, "stego.png")
        make_cover(self.cover)

    def tearDown(self):
        self.d.cleanup()

    def test_roundtrip_text(self):
        um.embed(self.cover, self.out, b"attack at dawn", "", "hunter2")
        name, data = um.extract(self.out, "hunter2")
        self.assertEqual(data, b"attack at dawn")
        self.assertEqual(name, "")

    def test_roundtrip_binary_with_name(self):
        blob = os.urandom(3000)
        um.embed(self.cover, self.out, blob, "key.bin", "pw")
        name, data = um.extract(self.out, "pw")
        self.assertEqual((name, data), ("key.bin", blob))

    def test_wrong_password(self):
        um.embed(self.cover, self.out, b"secret", "", "right")
        with self.assertRaises(um.StegoError):
            um.extract(self.out, "wrong")

    def test_clean_image_has_no_payload(self):
        with self.assertRaises(um.StegoError):
            um.extract(self.cover, "anything")

    def test_tamper_detected(self):
        um.embed(self.cover, self.out, b"x" * 500, "", "pw")
        arr = np.array(Image.open(self.out))
        arr[..., :3] ^= 1  # flip every LSB
        Image.fromarray(arr).save(self.out)
        with self.assertRaises(um.StegoError):
            um.extract(self.out, "pw")

    def test_only_lsbs_change(self):
        um.embed(self.cover, self.out, os.urandom(2000), "", "pw")
        a = np.array(Image.open(self.cover).convert("RGB")).astype(int)
        b = np.array(Image.open(self.out).convert("RGB")).astype(int)
        self.assertLessEqual(np.abs(a - b).max(), 1)

    def test_capacity_exceeded(self):
        with self.assertRaises(um.StegoError):
            um.embed(self.cover, self.out, os.urandom(40000), "", "pw")

    def test_alpha_preserved(self):
        make_cover(self.cover, alpha=True)
        um.embed(self.cover, self.out, b"hello", "", "pw")
        a = np.array(Image.open(self.cover))[..., 3]
        b = np.array(Image.open(self.out))[..., 3]
        self.assertTrue(np.array_equal(a, b))
        self.assertEqual(um.extract(self.out, "pw")[1], b"hello")

    def test_jpeg_output_rejected(self):
        with self.assertRaises(um.StegoError):
            um.embed(self.cover, os.path.join(self.d.name, "x.jpg"), b"a", "", "pw")

    def test_permutation_deterministic_and_keyed(self):
        k1, k2 = b"\x01" * 32, b"\x02" * 32
        p1 = um.keyed_permutation(k1, 5000)
        self.assertTrue(np.array_equal(p1, um.keyed_permutation(k1, 5000)))
        self.assertFalse(np.array_equal(p1, um.keyed_permutation(k2, 5000)))
        self.assertEqual(sorted(p1.tolist()), list(range(5000)))

    def test_same_input_different_output(self):
        # fresh random salt/nonce each time -> no deterministic fingerprint
        o2 = os.path.join(self.d.name, "stego2.png")
        um.embed(self.cover, self.out, b"same", "", "pw")
        um.embed(self.cover, o2, b"same", "", "pw")
        self.assertFalse(np.array_equal(np.array(Image.open(self.out)), np.array(Image.open(o2))))

    def test_detector_flags_high_fill(self):
        big = os.path.join(self.d.name, "big.png")
        make_cover(big, 512, 512, seed=3)
        # Real photos have skewed LSB pairs (LSB correlates with the upper bits). Mimic that
        # so the clean image is a fair negative: only ~20% of LSBs are 1.
        a = np.array(Image.open(big))
        rng = np.random.default_rng(7)
        a = (a & 0xFE) | (rng.random(a.shape) < 0.2).astype(np.uint8)
        Image.fromarray(a).save(big)
        um.embed(big, self.out, os.urandom(90000), "", "pw")  # ~92% fill, incompressible
        # The pairs-of-values statistic collapses toward its df as LSB pairs get equalised.
        clean = um.detect(big)["channels"]
        stego = um.detect(self.out)["channels"]
        for c in "RGB":
            self.assertLess(clean[c]["p"], 0.05)                     # clean: flagged as natural
            self.assertLess(stego[c]["chi2"], clean[c]["chi2"] / 50)  # stego: >50x lower chi2


if __name__ == "__main__":
    unittest.main()