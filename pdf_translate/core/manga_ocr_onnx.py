"""MangaOCR on ONNX Runtime (no PyTorch / transformers).

Model: data/models/manga-ocr-onnx/ (setup_models.ps1, from mayocream/manga-ocr-onnx):
  encoder_model.onnx  pixel_values (B,3,224,224) -> last_hidden_state
  decoder_model.onnx  input_ids (B,T) + encoder_hidden_states -> logits (B,T,V)
  vocab.txt           one token per line (BERT Japanese char vocab)
  *_int8.onnx         optional int8 copies, used when present (MANGA_OCR_INT8=0: fp32)

Speed (50 Japanese crops, 2 CPU cores, test bench in Environment.md):
  fp32 beam4 49.7 s | fp32 greedy 21.6 s | int8 beam4 27.7 s | int8 greedy 12.1 s
  exact match 88% / 94% / 88% / 94%  -> default: int8 + greedy with no_repeat_ngram_size=3.
  Greedy then drops finished rows from the batch: int8 greedy 12.9 s -> 6.5 s (same 94%).
MANGA_OCR_BEAMS=4 restores the model's own beam search (num_beams=4, length_penalty=2.0).
"""
import json
import os
import re
import threading

import numpy as np
from PIL import Image

MODEL_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "models", "manga-ocr-onnx"))
REQUIRED = ("encoder_model.onnx", "decoder_model.onnx", "vocab.txt")
MAX_NEW_TOKENS = 64          # same cap as the torch path (model.generate(max_new_tokens=64))


def available(model_dir: str = MODEL_DIR) -> bool:
    return all(os.path.isfile(os.path.join(model_dir, f)) for f in REQUIRED)


# ── text clean-up (same rules as manga_ocr.ocr.post_process) ──────────────────
def _h2z(text: str) -> str:
    """Half-width ASCII letters / digits / symbols -> full-width (jaconv.h2z ascii+digit)."""
    out = []
    for ch in text:
        o = ord(ch)
        if 0x21 <= o <= 0x7E:
            out.append(chr(o + 0xFEE0))
        elif ch == " ":
            out.append("　")
        else:
            out.append(ch)
    return "".join(out)


def post_process(text: str) -> str:
    text = "".join(text.split())
    text = text.replace("…", "...")
    text = re.sub("[・.]{2,}", lambda m: (m.end() - m.start()) * ".", text)
    return _h2z(text)


class MangaOcrOnnx:
    is_onnx = True

    def __init__(self, model_dir: str = MODEL_DIR, providers=None):
        import onnxruntime as ort
        self.model_dir = model_dir
        providers = providers or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.int8 = self._model_file("encoder_model").endswith("_int8.onnx")
        try:
            self._open(ort, opts, providers)
        except Exception:
            if not self.int8:
                raise
            self.int8 = False                      # unusable int8 copy: use the fp32 files
            self._open(ort, opts, providers)
        self.providers = self.encoder.get_providers()
        with open(os.path.join(model_dir, "vocab.txt"), encoding="utf-8") as f:
            self.vocab = [line.rstrip("\n") for line in f]
        cfg = self._json("preprocessor_config.json")
        size = cfg.get("size", 224)
        self.size = (size.get("width", 224), size.get("height", 224)) if isinstance(size, dict) else (size, size)
        self.mean = np.array(cfg.get("image_mean", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(cfg.get("image_std", [0.5, 0.5, 0.5]), dtype=np.float32).reshape(3, 1, 1)
        self.resample = cfg.get("resample", 2)               # 2 = bilinear (ViTImageProcessor default)
        gen = self._json("generation_config.json")
        self.start_id = int(gen.get("decoder_start_token_id", 2))
        self.eos_id = int(gen.get("eos_token_id", 3))
        self.pad_id = int(gen.get("pad_token_id", 0))
        self.special_max = 5                                  # ids < 5: [PAD] [UNK] [CLS] [SEP] [MASK]
        self.num_beams = int(os.getenv("MANGA_OCR_BEAMS", "1"))   # greedy: 2-4x faster, as accurate (see top)
        self.no_repeat = int(gen.get("no_repeat_ngram_size", 3))
        self.length_penalty = float(gen.get("length_penalty", 2.0))
        self.lock = threading.Lock()

    def _model_file(self, stem):
        int8 = os.path.join(self.model_dir, stem + "_int8.onnx")
        if os.getenv("MANGA_OCR_INT8", "1") != "0" and os.path.isfile(int8):
            return int8
        return os.path.join(self.model_dir, stem + ".onnx")

    def _open(self, ort, opts, providers):
        suffix = "_int8.onnx" if self.int8 else ".onnx"
        enc = ort.InferenceSession(os.path.join(self.model_dir, "encoder_model" + suffix), opts, providers=providers)
        dec = ort.InferenceSession(os.path.join(self.model_dir, "decoder_model" + suffix), opts, providers=providers)
        if "pixel_values" not in {i.name for i in enc.get_inputs()} or \
                not {"input_ids", "encoder_hidden_states"} <= {i.name for i in dec.get_inputs()}:
            raise ValueError(f"unexpected inputs in {suffix} MangaOCR model")
        self.encoder, self.decoder = enc, dec

    def _json(self, name):
        try:
            with open(os.path.join(self.model_dir, name), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def preprocess(self, img: Image.Image) -> np.ndarray:
        img = img.convert("L").convert("RGB").resize(self.size, self.resample)
        x = np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return (x - self.mean) / self.std

    def decode_ids(self, ids) -> str:
        toks = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i < self.special_max or i >= len(self.vocab):
                continue
            toks.append(self.vocab[i].replace("##", ""))
        return post_process("".join(toks))

    def _decode_step(self, ids, hidden):
        logits = self.decoder.run(None, {"input_ids": ids, "encoder_hidden_states": hidden})[0][:, -1, :]
        logits = logits.astype(np.float64)
        logits -= logits.max(-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(-1, keepdims=True))      # log-softmax

    def _ban_repeats(self, ids, logp):
        """no_repeat_ngram_size: a token may not complete an n-gram already in the sequence."""
        n = self.no_repeat
        if n <= 0 or ids.shape[1] < n:
            return
        for r in range(ids.shape[0]):
            seq = ids[r].tolist()
            prefix = seq[-(n - 1):]
            for i in range(len(seq) - n + 1):
                if seq[i:i + n - 1] == prefix:
                    logp[r, seq[i + n - 1]] = -np.inf

    def _beam_search(self, hidden):
        B, K, V = hidden.shape[0], self.num_beams, len(self.vocab)
        hid = np.repeat(hidden, K, axis=0)
        ids = np.full((B * K, 1), self.start_id, dtype=np.int64)
        scores = np.zeros((B, K))
        scores[:, 1:] = -1e9                      # step 1: expand beam 0 only
        hyps = [[] for _ in range(B)]              # (score, token list) per image
        done = np.zeros(B, dtype=bool)
        for step in range(MAX_NEW_TOKENS):
            logp = self._decode_step(ids, hid)
            self._ban_repeats(ids, logp)
            cand = (scores.reshape(-1, 1) + logp).reshape(B, K * V)
            top = np.argsort(-cand, axis=1)[:, :2 * K]
            parents = np.zeros((B, K), dtype=np.int64)
            tokens = np.full((B, K), self.pad_id, dtype=np.int64)
            new_scores = np.full((B, K), -1e9)
            for b in range(B):
                if done[b]:
                    continue
                k = 0
                for rank, flat in enumerate(top[b]):
                    beam, tok = divmod(int(flat), V)
                    sc = cand[b, flat]
                    if not np.isfinite(sc):
                        break
                    if tok == self.eos_id:
                        if rank < K:
                            seq = ids[b * K + beam, 1:].tolist()
                            hyps[b].append((sc / ((step + 1) ** self.length_penalty), seq))
                        continue
                    parents[b, k], tokens[b, k], new_scores[b, k] = beam, tok, sc
                    k += 1
                    if k == K:
                        break
                if len(hyps[b]) >= K:                      # early_stopping=True
                    done[b] = True
            rows = (np.arange(B)[:, None] * K + parents).reshape(-1)
            ids = np.concatenate([ids[rows], tokens.reshape(-1, 1)], axis=1)
            scores = new_scores
            if done.all():
                break
        out = []
        for b in range(B):
            if not hyps[b]:                                # ran out of steps: take live beams
                n = ids.shape[1] - 1
                hyps[b] = [(scores[b, k] / (n ** self.length_penalty), ids[b * K + k, 1:].tolist())
                           for k in range(K)]
            out.append(max(hyps[b], key=lambda h: h[0])[1])
        return out

    def _greedy(self, hidden):
        """Greedy decoding. Finished rows leave the batch: the decoder has no KV cache and
        re-reads the whole sequence every step, so a short line ("あ！") no longer pays for
        the longest line of its batch."""
        n = hidden.shape[0]
        seqs = [[] for _ in range(n)]
        active = np.arange(n)
        ids = np.full((n, 1), self.start_id, dtype=np.int64)
        for _ in range(MAX_NEW_TOKENS):
            logp = self._decode_step(ids, hidden[active])
            self._ban_repeats(ids, logp)
            nxt = logp.argmax(-1).astype(np.int64)
            keep = []
            for k, (row, tok) in enumerate(zip(active, nxt)):
                seqs[row].append(int(tok))
                if tok != self.eos_id:
                    keep.append(k)
            if not keep:
                break
            ids = np.concatenate([ids, nxt[:, None]], axis=1)[keep]
            active = active[keep]
        return seqs

    def batch(self, images) -> list:
        if not images:
            return []
        x = np.stack([self.preprocess(im) for im in images]).astype(np.float32)
        with self.lock:
            hidden = self.encoder.run(None, {"pixel_values": x})[0]
            seqs = self._beam_search(hidden) if self.num_beams > 1 else self._greedy(hidden)
        return [self.decode_ids(seq) for seq in seqs]

    def __call__(self, img: Image.Image) -> str:
        return self.batch([img])[0]
