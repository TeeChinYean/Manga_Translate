"""Glyphs in a flat white / black area are painted with the surrounding colour, without Telea."""
import unittest
from unittest import mock

import cv2
import numpy as np
from PIL import Image

import helpers  # noqa: F401
from core import renderer as R


def page(bg):
    img = np.full((200, 300, 3), bg, dtype=np.uint8)
    mask = np.zeros((200, 300), dtype=np.uint8)
    cv2.rectangle(img, (100, 80), (140, 90), (0, 0, 0) if bg > 128 else (255, 255, 255), -1)     # a glyph stroke
    cv2.rectangle(mask, (97, 77), (143, 93), 255, -1)
    return img, mask


class TeleaFlatFillTests(unittest.TestCase):
    def run_inpaint(self, img, mask, flat_fill=True):
        with mock.patch.object(R, "TELEA_FLAT_FILL", flat_fill), \
                mock.patch.object(R.cv2, "inpaint", wraps=cv2.inpaint) as telea:
            out = np.array(R._fast_telea_inpaint(Image.fromarray(img), Image.fromarray(mask)))
        return out, telea.call_count

    def test_white_balloon_and_black_area_need_no_telea(self):
        for bg in (255, 0):
            img, mask = page(bg)
            out, calls = self.run_inpaint(img, mask)
            self.assertEqual(calls, 0, bg)
            self.assertTrue((out[mask > 0] == bg).all(), "the glyph is gone, the hole has the surrounding colour")
            self.assertTrue(np.array_equal(out[mask == 0], img[mask == 0]), "nothing outside the mask changes")

    def test_textured_background_still_uses_telea(self):
        img, mask = page(255)
        noise = np.random.default_rng(0).integers(60, 200, img.shape, dtype=np.uint8)
        img[mask == 0] = noise[mask == 0]                             # screentone-like surroundings
        out, calls = self.run_inpaint(img, mask)
        self.assertEqual(calls, 1)
        self.assertTrue(np.array_equal(out[mask == 0], img[mask == 0]))

    def test_mixed_page_fills_the_flat_hole_and_inpaints_the_other(self):
        img, mask = page(255)
        img[:, 200:] = np.random.default_rng(1).integers(60, 200, (200, 100, 3), dtype=np.uint8)
        cv2.rectangle(mask, (230, 77), (270, 93), 255, -1)            # second hole, on the textured part
        with mock.patch.object(R.cv2, "inpaint", wraps=cv2.inpaint) as telea:
            out = np.array(R._fast_telea_inpaint(Image.fromarray(img), Image.fromarray(mask)))
        self.assertEqual(telea.call_count, 1)
        left_only = telea.call_args[0][1]
        self.assertFalse(left_only[:, :200].any(), "Telea only gets the hole that is not on a flat area")
        self.assertTrue((out[80:90, 100:140] == 255).all())

    def test_switch_off(self):
        img, mask = page(255)
        _, calls = self.run_inpaint(img, mask, flat_fill=False)
        self.assertEqual(calls, 1)


if __name__ == "__main__":
    unittest.main()
