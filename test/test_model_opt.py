"""Optimized model copies (optimize_models.py): run-time use in the detector and MangaOCR.
The optimizer itself is tested when the `onnx` package and the downloaded models are there:
    uv run --with onnx python -m unittest test.test_model_opt"""
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

import helpers  # noqa: F401
from core import extractor as ex
from core import manga_ocr_onnx as mo

try:
    import onnx  # noqa: F401
    HAVE_ONNX = True
except ImportError:
    HAVE_ONNX = False

ONNX_DIR = os.path.join(helpers.REPO, "pdf_translate", "data", "models", "onnx")
DET_SRC = os.path.join(ONNX_DIR, "comic-text-detector.onnx")


class FakeIO:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class FakeDetector:
    """Detector with a fixed input size that 'finds' one box (canvas coordinates)."""
    def __init__(self, h, w, box=(0, 0, 0, 0), providers=("CPUExecutionProvider",), outputs=2, fail=False):
        self.h, self.w, self.box, self.providers, self.outputs, self.fail = h, w, box, list(providers), outputs, fail
        self.calls = []

    def get_inputs(self):
        return [FakeIO("images", [1, 3, self.h, self.w])]

    def get_providers(self):
        return self.providers

    def run(self, _outs, feeds):
        if self.fail:
            raise RuntimeError("boom")
        x = feeds["images"]
        self.calls.append(x.shape)
        blk = np.zeros((1, 2, 7), dtype=np.float32)
        blk[0, 0] = [*self.box, 0.9, 0, 0]
        seg = np.zeros((1, 1, self.h, self.w), dtype=np.float32)
        out = [blk, seg, np.zeros((1, 2, self.h, self.w), dtype=np.float32)]
        return out[:self.outputs]


class DetectorInputTests(unittest.TestCase):
    def setUp(self):
        ex._COMIC_DETECTOR_RECT.clear()

    def tearDown(self):
        ex._COMIC_DETECTOR_RECT.clear()

    def test_input_size_fits_the_page(self):
        self.assertEqual(ex._detector_input_size(850, 597), (1024, 768))    # tankobon page
        self.assertEqual(ex._detector_input_size(850, 531), (1024, 640))
        self.assertEqual(ex._detector_input_size(850, 300), (1024, 640))    # never below 640
        self.assertEqual(ex._detector_input_size(600, 850), (768, 1024))    # spread
        self.assertEqual(ex._detector_input_size(800, 800), (1024, 1024))
        self.assertEqual(ex._detector_input_size(850, 840), (1024, 1024))

    def test_letterbox_maps_boxes_back_for_rect_and_square(self):
        img = np.full((850, 597, 3), 255, dtype=np.uint8)
        for h, w in ((1024, 768), (1024, 1024)):
            scale = min(w / 597, h / 850)
            dx, dy = (w - int(597 * scale)) // 2, (h - int(850 * scale)) // 2
            # a 100x200 box centred at (300, 400) of the page, in canvas coordinates
            sess = FakeDetector(h, w, box=(300 * scale + dx, 400 * scale + dy, 100 * scale, 200 * scale))
            seg = []
            boxes = ex._run_comic_detector(img, sess, out_seg=seg)
            self.assertEqual(sess.calls, [(1, 3, h, w)])
            self.assertEqual(len(boxes), 1)
            for got, want in zip(boxes[0], (250, 300, 350, 500)):
                self.assertLessEqual(abs(got - want), 2)
            self.assertEqual(seg[0].shape, (850, 597))

    def test_three_output_model_still_works(self):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(ex._run_comic_detector(img, FakeDetector(1024, 1024, outputs=3)), [])

    def test_rect_session_used_then_dropped_when_it_fails(self):
        img = np.full((850, 597, 3), 255, dtype=np.uint8)
        default = FakeDetector(1024, 1024, box=(512, 512, 100, 100))
        good = FakeDetector(1024, 768, box=(384, 512, 100, 100))
        ex._COMIC_DETECTOR_RECT[(1024, 768)] = good
        ex._detect_with_comic_detector(img, default)
        self.assertEqual((len(good.calls), len(default.calls)), (1, 0))
        ex._COMIC_DETECTOR_RECT[(1024, 768)] = FakeDetector(1024, 768, fail=True)
        seg = []
        self.assertEqual(len(ex._detect_with_comic_detector(img, default, out_seg=seg)), 1)
        self.assertEqual(len(seg), 1)
        self.assertIsNone(ex._COMIC_DETECTOR_RECT[(1024, 768)])              # not tried again
        ex._detect_with_comic_detector(img, default)
        self.assertEqual(len(default.calls), 2)

    def test_gpu_or_switched_off_keeps_square(self):
        ex._COMIC_DETECTOR_RECT[(1024, 768)] = FakeDetector(1024, 768)
        gpu = FakeDetector(1024, 1024, providers=("DmlExecutionProvider", "CPUExecutionProvider"))
        self.assertIs(ex._rect_detector(850, 597, gpu), gpu)
        cpu = FakeDetector(1024, 1024)
        old = ex.DETECTOR_RECT
        try:
            ex.DETECTOR_RECT = False
            self.assertIs(ex._rect_detector(850, 597, cpu), cpu)
        finally:
            ex.DETECTOR_RECT = old
        self.assertIsNot(ex._rect_detector(850, 597, cpu), cpu)

    def test_missing_file_falls_back_to_square(self):
        old = ex._DETECTOR_DIR
        try:
            ex._DETECTOR_DIR = tempfile.mkdtemp(prefix="mt_det_")
            cpu = FakeDetector(1024, 1024)
            self.assertIs(ex._rect_detector(850, 597, cpu), cpu)
        finally:
            ex._DETECTOR_DIR = old


class QuietThreadsTests(unittest.TestCase):
    class Opts:
        def __init__(self):
            self.entries = {}

        def add_session_config_entry(self, key, value):
            self.entries[key] = value

    def test_spinning_is_off_unless_ort_spin_is_set(self):
        from core import hardware
        old = os.environ.pop("ORT_SPIN", None)
        try:
            self.assertEqual(hardware.ort_quiet_threads(self.Opts()).entries, {"session.intra_op.allow_spinning": "0"})
            os.environ["ORT_SPIN"] = "1"
            self.assertEqual(hardware.ort_quiet_threads(self.Opts()).entries, {})
        finally:
            os.environ.pop("ORT_SPIN", None)
            if old is not None:
                os.environ["ORT_SPIN"] = old

    def test_real_sessions_accept_the_option(self):
        import onnxruntime as ort
        from core import hardware
        hardware.ort_quiet_threads(ort.SessionOptions())      # must not raise on the installed onnxruntime
        self.assertIsInstance(ex._detector_options(ort), ort.SessionOptions)


# ── MangaOCR split decoder ────────────────────────────────────────────────────
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "あ", "い", "う", "え"]
PLANS = {0: [5, 6, 7, 8, 5], 1: [6], 2: [7, 8, 5]}     # image id -> tokens before [SEP]


class FakeEncoder:
    def __init__(self):
        self.batches = []

    def run(self, _outs, feeds):
        x = feeds["pixel_values"]
        self.batches.append(x.shape[0])
        # the image id is its pixel value (see images())
        return [np.round(x[:, 0, 0, 0]).reshape(-1, 1, 1).astype(np.float32)]


def _logits(image_ids, ids):
    n, t = ids.shape
    out = np.zeros((n, t, len(VOCAB)), dtype=np.float32)
    for r, img in enumerate(image_ids):
        plan = PLANS[int(img)]
        out[r, -1, plan[t - 1] if t - 1 < len(plan) else 3] = 10.0
    return out


class FakeDecoder:
    def run(self, _outs, feeds):
        return [_logits(feeds["encoder_hidden_states"][:, 0, 0], feeds["input_ids"])]


class FakeCross:
    calls = 0

    def run(self, _outs, feeds):
        self.calls += 1
        h = feeds["encoder_hidden_states"]
        return [np.array([h.shape[0]], dtype=np.int64), np.array([197], dtype=np.int64), h * 1.0]


class FakeStep:
    def run(self, _outs, feeds):
        ids = feeds["input_ids"]
        if int(feeds["count"][0]) != ids.shape[0] or feeds["kv"].shape[0] != ids.shape[0] or int(feeds["seq"][0]) != 197:
            raise AssertionError("carried tensors do not match the batch")
        return [_logits(feeds["kv"][:, 0, 0], ids)]


class FakeCachedStep:
    """Step with a cache: gets one token + the position, the cache remembers every earlier token."""
    def run(self, outs, feeds):
        ids, past = feeds["input_ids"], feeds["past_k_0"]
        t = int(feeds["position_ids"][0, 0])
        if ids.shape[1] != 1 or past.shape != (ids.shape[0], 1, 1, t) or int(feeds["count"][0]) != ids.shape[0]:
            raise AssertionError(f"cache does not match the step (ids {ids.shape}, past {past.shape}, position {t})")
        if t and not np.array_equal(past[:, 0, 0, -1], feeds["kv"][:, 0, 0] * 100 + (t - 1)):
            raise AssertionError("cache rows were mixed up")
        logits = np.zeros((ids.shape[0], 1, len(VOCAB)), dtype=np.float32)
        for r, img in enumerate(feeds["kv"][:, 0, 0]):
            plan = PLANS[int(img)]
            # the plan repeats tokens, so beams of one image differ only by score: fine for the check above
            logits[r, 0, plan[t] if t < len(plan) else 3] = 10.0
        mark = (feeds["kv"][:, 0, 0] * 100 + t).reshape(-1, 1, 1, 1).astype(np.float32)
        assert outs == ["logits", "present_k_0"]
        return [logits, np.concatenate([past, mark], axis=3)]


def fake_ocr(split: bool, beams: int = 1, enc_batch: int = 1, cached: bool = False):
    m = mo.MangaOcrOnnx.__new__(mo.MangaOcrOnnx)
    m.vocab = VOCAB
    m.encoder, m.decoder = FakeEncoder(), FakeDecoder()
    if split or cached:
        m.cross, m.step, m.decoder = FakeCross(), FakeStep(), None
        m.carried, m.kinds = ("count", "seq", "kv"), ("count", "const", "rows")
    if cached:
        m.step = FakeCachedStep()
        m.past_names, m.past_shapes, m.step_outputs = ("past_k_0",), ((None, 1, 1, 0),), ["logits", "present_k_0"]
    m.enc_batch = enc_batch
    m.start_id, m.eos_id, m.pad_id, m.special_max = 2, 3, 0, 5
    m.num_beams, m.no_repeat, m.length_penalty = beams, 0, 2.0
    m.size, m.resample = (4, 4), 2
    m.mean = np.zeros((3, 1, 1), dtype=np.float32)
    m.std = np.ones((3, 1, 1), dtype=np.float32) / 255.0      # preprocess() then returns the grey level
    m.lock = threading.Lock()
    return m


def images(ids):
    from PIL import Image
    return [Image.new("RGB", (8, 8), (i, i, i)) for i in ids]


class SplitDecoderTests(unittest.TestCase):
    WANT = ["あいうえあ", "い", "うえあ", "い"]

    def test_carried_kind(self):
        rows2, rows3 = np.zeros((2, 4, 5)), np.zeros((3, 4, 5))
        self.assertEqual(mo._carried_kind(rows2, rows3), "rows")
        self.assertEqual(mo._carried_kind(np.array([2]), np.array([3])), "count")
        self.assertEqual(mo._carried_kind(np.array([197]), np.array([197])), "const")
        with self.assertRaises(ValueError):
            mo._carried_kind(np.array([5]), np.array([9]))

    def test_split_reads_the_same_text_as_the_plain_decoder(self):
        for beams in (1, 3):
            plain = fake_ocr(False, beams).batch(images([0, 1, 2, 1]))
            m = fake_ocr(True, beams)
            self.assertEqual(m.batch(images([0, 1, 2, 1])), plain, beams)
            self.assertEqual(plain, self.WANT, beams)
            self.assertEqual(m.cross.calls, 1, "cross-attention tensors are computed once per batch")

    def test_cached_decoder_reads_the_same_text(self):
        for beams in (1, 3):
            m = fake_ocr(False, beams, cached=True)
            self.assertEqual(m.batch(images([0, 1, 2, 1])), self.WANT, beams)
            self.assertEqual(m.cross.calls, 1)

    @unittest.skipUnless(mo.available() and os.path.isfile(os.path.join(mo.MODEL_DIR, "decoder_cached.onnx")),
                         "cached MangaOCR decoder not built (optimize_models.py)")
    def test_real_cached_model_reads_the_same(self):
        from PIL import Image
        rng = np.random.default_rng(5)
        crops = [Image.fromarray(rng.integers(0, 255, (60 + 20 * i, 40 + 10 * i, 3), dtype=np.uint8)) for i in range(4)]
        env = {k: os.environ.get(k) for k in ("MANGA_OCR_KV_CACHE", "MANGA_OCR_INT8")}
        try:
            os.environ["MANGA_OCR_INT8"] = "0"                 # fp32: the cache gives the same logits
            os.environ["MANGA_OCR_KV_CACHE"] = "0"
            plain = mo.MangaOcrOnnx()
            os.environ["MANGA_OCR_KV_CACHE"] = "1"
            cached = mo.MangaOcrOnnx()
        finally:
            for k, v in env.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.assertFalse(plain.past_names)
        self.assertEqual(len(cached.past_names), 4)
        self.assertEqual(cached.batch(crops), plain.batch(crops))
        cached.num_beams = plain.num_beams = 3
        self.assertEqual(cached.batch(crops[:2]), plain.batch(crops[:2]))

    def test_encoder_runs_one_crop_at_a_time_by_default(self):
        m = fake_ocr(False)
        m.batch(images([0, 1, 2]))
        self.assertEqual(m.encoder.batches, [1, 1, 1])
        m = fake_ocr(False, enc_batch=8)
        self.assertEqual(m.batch(images([0, 1, 2])), self.WANT[:3])
        self.assertEqual(m.encoder.batches, [3])

    @unittest.skipUnless(mo.available() and os.path.isfile(os.path.join(mo.MODEL_DIR, "decoder_step_int8.onnx"))
                         and os.path.isfile(os.path.join(mo.MODEL_DIR, "encoder_model_int8.onnx")),
                         "split MangaOCR decoder not built (optimize_models.py)")
    def test_real_split_model_reads_the_same(self):
        from PIL import Image
        rng = np.random.default_rng(3)
        crops = [Image.fromarray(rng.integers(0, 255, (60 + 20 * i, 40 + 10 * i, 3), dtype=np.uint8)) for i in range(5)]
        old = os.environ.get("MANGA_OCR_SPLIT")
        try:
            os.environ["MANGA_OCR_SPLIT"] = "0"
            plain = mo.MangaOcrOnnx()
            os.environ["MANGA_OCR_SPLIT"] = "1"
            split = mo.MangaOcrOnnx()
        finally:
            os.environ.pop("MANGA_OCR_SPLIT", None) if old is None else os.environ.__setitem__("MANGA_OCR_SPLIT", old)
        self.assertIsNone(plain.step)
        self.assertIsNotNone(split.step)
        self.assertIsNone(split.decoder, "the downloaded decoder is not loaded next to the split one")
        self.assertEqual(split.batch(crops), plain.batch(crops))
        split.num_beams = plain.num_beams = 4
        self.assertEqual(split.batch(crops[:3]), plain.batch(crops[:3]))


# ── optimizer (needs onnx + the downloaded models) ────────────────────────────
@unittest.skipUnless(HAVE_ONNX, "onnx not installed (uv run --with onnx ...)")
class OptimizerTests(unittest.TestCase):
    def _tiny(self):
        from onnx import helper, TensorProto
        nodes = [helper.make_node("Relu", ["x"], ["a"]), helper.make_node("Neg", ["a"], ["keep"]),
                 helper.make_node("Add", ["a", "w"], ["dead"])]
        w = helper.make_tensor("w", TensorProto.FLOAT, [1], [1.0])
        vi = lambda n: helper.make_tensor_value_info(n, TensorProto.FLOAT, [1])
        return helper.make_model(helper.make_graph(nodes, "g", [vi("x")], [vi("keep"), vi("dead")], [w]))

    def test_prune_outputs_drops_dead_nodes_and_weights(self):
        import optimize_models as om
        m = om.prune_outputs(self._tiny(), ["keep"])
        self.assertEqual([n.op_type for n in m.graph.node], ["Relu", "Neg"])
        self.assertEqual(len(m.graph.initializer), 0)
        self.assertEqual([o.name for o in m.graph.output], ["keep"])
        with self.assertRaises(ValueError):
            om.prune_outputs(self._tiny(), ["nope"])

    def test_half_precision_encoder_copy_only_where_it_can_be_used(self):
        import optimize_models as om
        lines = []
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(om.optimize_manga_encoder(d, log=lines.append, wanted=True))
            self.assertIn("not found", lines[-1])
            open(os.path.join(d, om.ENC_SRC), "wb").close()
            self.assertFalse(om.optimize_manga_encoder(d, log=lines.append, wanted=False))
            self.assertIn("no second", lines[-1])
            with mock.patch.object(om, "half_precision_copy", side_effect=ImportError("onnxconverter_common")), \
                    mock.patch("onnx.load", return_value=None):
                self.assertFalse(om.optimize_manga_encoder(d, log=lines.append, wanted=True))
            self.assertIn("onnxconverter-common", lines[-1])
            self.assertEqual(os.listdir(d), [om.ENC_SRC], "nothing half-written is left behind")

    def test_half_precision_copy_keeps_float32_inputs_and_the_output(self):
        import optimize_models as om
        try:
            import onnxconverter_common  # noqa: F401
        except ImportError:
            self.skipTest("onnxconverter-common not installed (uv run --with onnxconverter-common ...)")
        import onnxruntime as ort
        from onnx import helper, numpy_helper, TensorProto
        w = numpy_helper.from_array(np.random.default_rng(0).standard_normal((4, 3)).astype(np.float32), "w")
        g = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "g",
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 4])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 3])], [w])
        model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        half = om.half_precision_copy(model)
        self.assertEqual(half.graph.initializer[0].data_type, TensorProto.FLOAT16)
        self.assertEqual(half.graph.input[0].type.tensor_type.elem_type, TensorProto.FLOAT)
        x = np.random.default_rng(1).standard_normal((2, 4)).astype(np.float32)
        try:
            got = ort.InferenceSession(half.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        except Exception as e:
            self.skipTest(f"this onnxruntime cannot run half precision on the CPU ({e})")
        self.assertTrue(np.allclose(got, x @ numpy_helper.to_array(w), atol=1e-2))

    @unittest.skipUnless(os.path.isfile(DET_SRC), "comic-text-detector.onnx not downloaded")
    def test_detector_copies_match_the_download(self):
        import onnxruntime as ort
        import optimize_models as om
        tmp = tempfile.mkdtemp(prefix="mt_opt_")
        try:
            shutil.copy(DET_SRC, tmp)
            logs = []
            self.assertTrue(om.optimize_detector(tmp, log=logs.append))        # checks itself against the original
            self.assertTrue(os.path.isfile(os.path.join(tmp, om.det_variant_name(1024, 768))))
            self.assertTrue(os.path.isfile(os.path.join(tmp, om.det_variant_name(640, 1024))))
            sess = ort.InferenceSession(os.path.join(tmp, om.det_variant_name(1024, 768)), providers=["CPUExecutionProvider"])
            self.assertEqual([o.name for o in sess.get_outputs()], ["blk", "seg"])
            self.assertEqual(sess.get_inputs()[0].shape, [1, 3, 1024, 768])
            logs.clear()
            self.assertTrue(om.optimize_detector(tmp, log=logs.append))        # second run: nothing to do
            self.assertTrue(logs and logs[0].lstrip().startswith("ok"), logs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(os.path.isfile(os.path.join(mo.MODEL_DIR, "decoder_model_int8.onnx")), "MangaOCR int8 not downloaded")
    def test_decoder_split_matches_the_download(self):
        import optimize_models as om
        tmp = tempfile.mkdtemp(prefix="mt_opt_")
        try:
            shutil.copy(os.path.join(mo.MODEL_DIR, "decoder_model_int8.onnx"), tmp)
            logs = []
            self.assertTrue(om.optimize_manga_decoder(tmp, log=logs.append))   # compares logits itself
            self.assertTrue(os.path.isfile(os.path.join(tmp, "decoder_step_int8.onnx")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "decoder_cross_int8.onnx")))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "decoder_cached_int8.onnx")), logs)
            self.assertFalse([f for f in os.listdir(tmp) if f.endswith(".part")])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
