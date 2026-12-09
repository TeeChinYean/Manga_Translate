"""MangaOCR on ONNX Runtime: clean-up rules, decoding, and (when downloaded) the real model."""
import glob
import os
import unittest

import numpy as np

import helpers  # noqa: F401
from core import manga_ocr_onnx as mo


class PostProcessTests(unittest.TestCase):
    def test_rules_match_manga_ocr(self):
        self.assertEqual(mo.post_process("待 って …"), "待って．．．")
        self.assertEqual(mo.post_process("ABC123!"), "ＡＢＣ１２３！")
        self.assertEqual(mo.post_process("え・・・"), "え．．．")


class FakeSession:
    """Decoder that wants to emit `plan` then [SEP]; logits favour plan[t] at step t."""
    def __init__(self, plan, vocab_size, eos=3):
        self.plan, self.V, self.eos = plan, vocab_size, eos

    def run(self, _outs, feeds):
        if "pixel_values" in feeds:
            return [np.zeros((feeds["pixel_values"].shape[0], 4, 8), dtype=np.float32)]
        ids = feeds["input_ids"]
        n, t = ids.shape
        logits = np.zeros((n, t, self.V), dtype=np.float32)
        step = t - 1
        tok = self.plan[step] if step < len(self.plan) else self.eos
        logits[:, -1, tok] = 10.0
        return [logits]


def fake_model(plan, beams):
    m = mo.MangaOcrOnnx.__new__(mo.MangaOcrOnnx)
    m.vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "あ", "い", "##う"]
    m.encoder = FakeSession(plan, len(m.vocab))
    m.decoder = m.encoder
    m.start_id, m.eos_id, m.pad_id, m.special_max = 2, 3, 0, 5
    m.num_beams, m.no_repeat, m.length_penalty = beams, 3, 2.0
    m.size, m.resample = (8, 8), 2
    m.mean = np.full((3, 1, 1), 0.5, dtype=np.float32)
    m.std = np.full((3, 1, 1), 0.5, dtype=np.float32)
    import threading
    m.lock = threading.Lock()
    return m


class DecodeTests(unittest.TestCase):
    def test_decode_ids(self):
        m = fake_model([], 1)
        self.assertEqual(m.decode_ids([5, 7, 1, 6, 3, 5]), "あうい")   # ## stripped, specials dropped, stop at SEP

    def test_greedy_and_beam_same_on_clear_input(self):
        from PIL import Image
        img = Image.new("RGB", (20, 20), "white")
        for beams in (1, 4):
            self.assertEqual(fake_model([5, 6], beams).batch([img, img]), ["あい", "あい"], beams)

    def test_no_repeat_ngram_bans_repeat(self):
        m = fake_model([], 1)
        ids = np.array([[2, 5, 5, 5]], dtype=np.int64)       # [CLS] あ あ あ
        logp = np.zeros((1, 8))
        m._ban_repeats(ids, logp)
        self.assertEqual(logp[0, 5], -np.inf)                 # a 4th あ would repeat the 3-gram あああ
        self.assertEqual(logp[0, 6], 0.0)

def _jp_font():
    for path in glob.glob("/usr/share/fonts/**/NotoSerifCJK-Bold.ttc", recursive=True):
        from PIL import ImageFont
        for i in range(10):
            try:
                f = ImageFont.truetype(path, 40, index=i)
            except Exception:
                break
            if "JP" in f.getname()[0]:
                return f
    return None


@unittest.skipUnless(mo.available(), "MangaOCR ONNX model not downloaded (setup_models.ps1)")
class RealModelTests(unittest.TestCase):
    def test_defaults_greedy_and_int8_when_present(self):
        m = mo.MangaOcrOnnx()
        self.assertEqual(m.num_beams, 1)
        has_int8 = os.path.isfile(os.path.join(mo.MODEL_DIR, "encoder_model_int8.onnx"))
        self.assertEqual(m.int8, has_int8)

    def test_broken_int8_falls_back_to_fp32(self):
        import shutil, tempfile
        d = tempfile.mkdtemp()
        for f in os.listdir(mo.MODEL_DIR):
            if not f.endswith("_int8.onnx"):
                os.symlink(os.path.join(mo.MODEL_DIR, f), os.path.join(d, f))
        for f in ("encoder_model_int8.onnx", "decoder_model_int8.onnx"):
            open(os.path.join(d, f), "wb").write(b"not an onnx file")
        m = mo.MangaOcrOnnx(model_dir=d)
        self.assertFalse(m.int8)
        shutil.rmtree(d)

    def test_reads_japanese(self):
        font = _jp_font()
        if font is None:
            self.skipTest("no Japanese font on this machine")
        from PIL import Image, ImageDraw
        text = "今日はいい天気ですね"
        img = Image.new("RGB", (int(font.getlength(text)) + 40, 80), "white")
        ImageDraw.Draw(img).text((20, 15), text, font=font, fill="black")
        self.assertEqual(mo.MangaOcrOnnx()(img), text)


if __name__ == "__main__":
    unittest.main()
