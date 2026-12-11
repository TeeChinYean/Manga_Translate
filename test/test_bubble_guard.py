"""Text in a closed speech balloon is not outlined lettering: the balloon must survive."""
import unittest

import cv2
import numpy as np
from PIL import Image

import helpers  # noqa: F401
from core import renderer as R


def art_page(h=500, w=500):
    """Mid-tone noisy 'artwork' (never white, never flat)."""
    return np.random.default_rng(1).integers(90, 170, (h, w), dtype=np.uint8)


def draw_text(gray, seg, x0, y0, x1, y1, value=0):
    """Fake glyphs: short thick strokes in the box, also marked in the detector text mask."""
    for y in range(y0 + 6, y1 - 6, 22):
        for x in range(x0 + 6, x1 - 6, 22):
            cv2.rectangle(gray, (x, y), (x + 12, y + 3), value, -1)
            cv2.rectangle(gray, (x + 4, y), (x + 7, y + 12), value, -1)
            cv2.rectangle(seg, (x, y), (x + 12, y + 12), 255, -1)


BOX = (200, 150, 300, 350)       # text box (x0, y0, x1, y1)


def balloon_page(outline=True, closed=True):
    # without an outline the balloon lies on a smooth mid tone (nothing dark around it)
    gray = art_page() if outline else np.full((500, 500), 150, dtype=np.uint8)
    seg = np.zeros((500, 500), dtype=np.uint8)
    cv2.ellipse(gray, (250, 250), (75, 130), 0, 0, 360, 255, -1)
    if outline:
        cv2.ellipse(gray, (250, 250), (75, 130), 0, 0, 360, 0, 3)
    if not closed:
        cv2.rectangle(gray, (250, 240), (499, 262), 255, -1)       # the white runs out of the picture
    draw_text(gray, seg, *BOX)
    return gray, seg


def outlined_lettering_page():
    """Dark strokes with a white rim directly on the artwork (no balloon)."""
    gray, seg = art_page(), np.zeros((500, 500), dtype=np.uint8)
    strokes = np.zeros_like(gray)
    draw_text(strokes, seg, *BOX, value=255)
    rim = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    gray[rim > 0] = 255
    gray[strokes > 0] = 0
    return gray, seg


class ClosedBubbleTests(unittest.TestCase):
    def test_balloon_with_outline(self):
        gray, seg = balloon_page()
        self.assertTrue(R._closed_bubble(gray, seg, *BOX))

    def test_light_grey_balloon_on_black(self):
        gray, seg = np.zeros((500, 500), dtype=np.uint8), np.zeros((500, 500), dtype=np.uint8)
        cv2.ellipse(gray, (250, 250), (75, 130), 0, 0, 360, 210, -1)
        draw_text(gray, seg, *BOX)
        self.assertTrue(R._closed_bubble(gray, seg, *BOX))

    def test_not_a_balloon(self):
        for name, (gray, seg) in (("outlined lettering", outlined_lettering_page()),
                                  ("white shape on a smooth tone, no outline", balloon_page(outline=False)),
                                  ("open white area", balloon_page(closed=False)),
                                  ("text on artwork", (lambda g, s: (draw_text(g, s, *BOX), (g, s))[1])(art_page(), np.zeros((500, 500), np.uint8)))):
            self.assertFalse(R._closed_bubble(gray, seg, *BOX), name)
        gray, _ = balloon_page()
        self.assertFalse(R._closed_bubble(gray, None, *BOX), "no detector mask: old path")


class MaskRoutingTests(unittest.TestCase):
    def masks(self, gray, seg):
        ok, png = cv2.imencode(".png", seg)
        page = {"page_num": 1, "_text_mask_png": png.tobytes(),
                "blocks": [{"id": 1, "bbox": list(BOX), "text": "あ"}]}
        img = Image.fromarray(cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB))
        return R.PDFLayoutRenderer()._build_masks(img, 1.0, page, {(1, 1): "译文"})

    def test_balloon_is_kept_and_only_glyphs_are_erased(self):
        gray, seg = balloon_page()
        prep = self.masks(gray, seg)
        self.assertIsNone(prep["lama_mask"], "a balloon needs no LaMa")
        mask = prep["telea_mask"] > 0
        self.assertTrue(mask[seg > 0].mean() > 0.9, "glyphs are erased")
        interior = np.zeros_like(gray)
        cv2.ellipse(interior, (250, 250), (75, 130), 0, 0, 360, 255, -1)
        self.assertLess(mask[interior > 0].mean(), 0.6, "not the whole balloon")
        outline = np.zeros_like(gray)
        cv2.ellipse(outline, (250, 250), (75, 130), 0, 0, 360, 255, 3)
        self.assertLess(mask[outline > 0].mean(), 0.2, "the outline stays")
        self.assertTrue(prep["blocks"][0][6]["clean_bg"])

    def test_outlined_lettering_still_goes_to_lama_with_its_rim(self):
        gray, seg = outlined_lettering_page()
        prep = self.masks(gray, seg)
        self.assertIsNotNone(prep["lama_mask"])
        rim = (gray == 255)
        self.assertGreater((prep["lama_mask"] > 0)[rim].mean(), 0.9, "the white rim is erased too")

    def test_guard_can_be_switched_off(self):
        from unittest import mock
        gray, seg = balloon_page()
        with mock.patch.object(R, "_closed_bubble", side_effect=AssertionError("must not be called")), \
                mock.patch.object(R, "BUBBLE_GUARD", False):
            self.masks(gray, seg)


if __name__ == "__main__":
    unittest.main()
