"""LaMa with a free input size (lama_dyn.onnx): small regions run in small windows."""
import os
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import helpers  # noqa: F401
from core import renderer as R

try:
    import onnx  # noqa: F401
    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False

LAMA_SRC = os.path.join(helpers.REPO, "pdf_translate", "data", "models", "onnx", "lama_fp32.onnx")


class FakeLama:
    """Paints every pixel mid-grey (0..255 scale) and records the window sizes it was given."""
    def __init__(self, dynamic):
        self.dynamic, self.shapes = dynamic, []

    def run(self, _outs, feeds):
        img, mask = feeds["l_image_"], feeds["l_mask_"]
        assert img.shape[2:] == mask.shape[2:] and img.shape[1] == 3 and mask.shape[1] == 1
        self.shapes.append(img.shape[2:])
        return [np.full(img.shape, 128.0, dtype=np.float32)]


def textured_page(h=1600, w=1100):
    """Noisy mid-tone page: no flat area, so every hole really goes to LaMa."""
    return np.random.default_rng(0).integers(60, 200, (h, w, 3), dtype=np.uint8)


class PlanTests(unittest.TestCase):
    def test_small_region_gets_the_minimum_window(self):
        x0, y0, x1, y1, tw, th = R._lama_plan(500, 700, 676, 946, 1100, 1600)      # 176 x 246 region
        self.assertEqual((tw, th), (256, 256))
        self.assertEqual((x1 - x0, y1 - y0), (256, 256))
        self.assertTrue(x0 <= 500 and x1 >= 676 and y0 <= 700 and y1 >= 946, "window holds the region")

    def test_tall_region_is_not_padded_to_a_square(self):
        x0, y0, x1, y1, tw, th = R._lama_plan(100, 200, 250, 700, 1100, 1600)      # 150 x 500 column
        self.assertEqual((tw, th), (256, 512))
        self.assertEqual((x1 - x0, y1 - y0), (256, 512))

    def test_sides_are_rounded_up_to_the_step(self):
        *_, tw, th = R._lama_plan(0, 0, 300, 410, 1100, 1600)
        self.assertEqual((tw, th), (320, 416))

    def test_big_region_is_scaled_down_like_before(self):
        x0, y0, x1, y1, tw, th = R._lama_plan(100, 300, 868, 600, 1100, 1600)      # 768 x 300 -> scale 2/3
        self.assertEqual((tw, th), (512, 256))
        self.assertEqual((x1 - x0, y1 - y0), (768, 384))                           # 256 model px = 384 page px

    def test_window_stays_inside_the_page(self):
        x0, y0, x1, y1, tw, th = R._lama_plan(1000, 1500, 1100, 1600, 1100, 1600)  # bottom-right corner
        self.assertEqual((x1, y1, x1 - x0, y1 - y0), (1100, 1600, 256, 256))
        x0, y0, x1, y1, tw, th = R._lama_plan(0, 0, 100, 100, 200, 180)            # page smaller than the window
        self.assertEqual((x0, y0, x1, y1, tw, th), (0, 0, 200, 180, 256, 256))


class WindowRunTests(unittest.TestCase):
    def test_exact_padded_and_scaled_windows_return_the_crop_size(self):
        for (h, w), (tw, th) in (((256, 256), (256, 256)), ((180, 200), (256, 256)), ((384, 768), (512, 256))):
            sess = FakeLama(True)
            crop = textured_page(h, w)
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[10:40, 10:60] = 255
            out = R._lama_inpaint_window(sess, crop, mask, tw, th)
            self.assertEqual(out.shape, (h, w, 3))
            self.assertEqual(sess.shapes, [(th, tw)])
            self.assertTrue((np.abs(out.astype(int) - 128) <= 1).all())


class InpaintTests(unittest.TestCase):
    def run_page(self, dynamic, holes):
        page = textured_page()
        mask = np.zeros(page.shape[:2], dtype=np.uint8)
        for x0, y0, x1, y1 in holes:
            mask[y0:y1, x0:x1] = 255
        sess = FakeLama(dynamic)
        with mock.patch.object(R, "_get_lama_session", return_value=sess):
            out = np.array(R._lama_inpaint(Image.fromarray(page), Image.fromarray(mask)))
        return page, mask, out, sess

    def test_small_holes_use_small_windows_and_only_the_holes_change(self):
        holes = [(300, 300, 380, 420), (700, 1200, 760, 1300)]
        page, mask, out, sess = self.run_page(True, holes)
        self.assertEqual(sorted(sess.shapes), [(256, 256), (256, 256)])
        self.assertTrue(np.array_equal(out[mask == 0], page[mask == 0]), "pixels outside the holes are untouched")
        self.assertTrue((np.abs(out[mask > 0].astype(int) - 128) <= 1).all())

    def test_fixed_size_model_keeps_512_windows(self):
        _, _, _, sess = self.run_page(False, [(300, 300, 380, 420)])
        self.assertEqual(sess.shapes, [(512, 512)])

    def test_dynamic_session_is_detected_from_the_input_shape(self):
        class IO:
            def __init__(self, name, shape):
                self.name, self.shape = name, shape

        class Sess:
            def __init__(self, hw):
                self.hw = hw

            def get_inputs(self):
                return [IO("image", ["batch", 3, *self.hw]), IO("mask", ["batch", 1, *self.hw])]
        self.assertFalse(R._OnnxLamaSession(Sess([512, 512])).dynamic)
        self.assertTrue(R._OnnxLamaSession(Sess(["height", "width"])).dynamic)

    def test_dynamic_model_is_preferred_and_can_be_switched_off(self):
        d = tempfile.mkdtemp(prefix="mt_lama_")
        try:
            for name in ("lama_dyn.onnx", "lama_fp32.onnx"):
                open(os.path.join(d, name), "w").close()
            with mock.patch.object(R, "_LAMA_ONNX_DIR", d), mock.patch.dict(os.environ, {"LAMA_ONNX_MODEL": ""}):
                self.assertEqual(os.path.basename(R._lama_onnx_path()), "lama_dyn.onnx" if R.LAMA_DYNAMIC else "lama_fp32.onnx")
                with mock.patch.object(R, "_LAMA_ONNX_CANDIDATES", ["lama_fp32.onnx", "lama.onnx"]):   # LAMA_DYNAMIC=0
                    self.assertEqual(os.path.basename(R._lama_onnx_path()), "lama_fp32.onnx")
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE_ONNX, "onnx not installed (uv run --with onnx ...)")
class LamaOptimizerTests(unittest.TestCase):
    def test_free_input_size(self):
        from onnx import helper, TensorProto
        import optimize_models as om
        img = helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, 512, 512])
        msk = helper.make_tensor_value_info("mask", TensorProto.FLOAT, ["batch", 1, 512, 512])
        out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 3, 512, 512])
        m = helper.make_model(helper.make_graph([helper.make_node("Mul", ["image", "mask"], ["output"])], "g", [img, msk], [out]))
        self.assertEqual(om.free_input_size(m), 2)
        dims = [d.dim_param or d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
        self.assertEqual(dims, ["batch", 3, "height", "width"])

    @unittest.skipUnless(os.path.isfile(LAMA_SRC) and os.getenv("TEST_LAMA_OPT") == "1",
                         "slow (208 MB copy + 3 LaMa runs): set TEST_LAMA_OPT=1")
    def test_real_model(self):
        import optimize_models as om
        tmp = tempfile.mkdtemp(prefix="mt_lama_")
        try:
            shutil.copy(LAMA_SRC, tmp)
            logs = []
            self.assertTrue(om.optimize_lama(tmp, log=logs.append), logs)      # compares 512x512 with the original itself
            self.assertTrue(os.path.isfile(os.path.join(tmp, om.LAMA_DYN)))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
