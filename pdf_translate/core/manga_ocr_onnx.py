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

Optional split decoder (optimize_models.py writes decoder_cross*.onnx + decoder_step*.onnx):
  the downloaded decoder has no cache and recomputes the cross-attention keys / values of the
  image for every token. Split: they are computed once per crop, each step only reads them.
  Same logits (int8: bit-identical). MANGA_OCR_SPLIT=0 uses the downloaded decoder.
  decoder_cached*.onnx (CPU only) also caches self-attention: each step reads one new token
  instead of the whole line. fp32: same logits; int8: logits differ by < 0.3 (value ranges are
  measured per call), same text on the test crops. MANGA_OCR_KV_CACHE=0 uses decoder_step.
Encoder: one crop per run on the CPU (MANGA_OCR_ENC_BATCH, default 1). Measured 2026-12-11 on
  4 cores, 16 crops, int8: batch 16 1.69 s | 8 1.71 s | 4 1.61 s | 2 1.51 s | 1 1.36 s.
"""
import json
import logging
import os
import re
import threading

import numpy as np
from PIL import Image

MODEL_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "models", "manga-ocr-onnx"))
REQUIRED = ("encoder_model.onnx", "decoder_model.onnx", "vocab.txt")
MAX_NEW_TOKENS = 64          # same cap as the torch path (model.generate(max_new_tokens=64))
logger = logging.getLogger(__name__)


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


def _model_gate():
    """One extraction model at a time (core.cpu_budget); nothing when used outside the app."""
    try:
        from core import cpu_budget
        return cpu_budget.model_gate()
    except ImportError:
        import contextlib
        return contextlib.nullcontext()


def _carried_kind(a, b) -> str:
    """How a tensor of the split decoder follows the batch, from runs with 2 and 3 images:
    'rows' = one row per image, 'count' = holds the batch size, 'const' = the same for any batch."""
    if a.ndim >= 2 and a.shape[0] == 2 and b.shape[0] == 3:
        return "rows"
    if a.size == 1 and b.size == 1 and int(a.reshape(-1)[0]) == 2 and int(b.reshape(-1)[0]) == 3:
        return "count"
    if a.shape == b.shape and np.array_equal(a, b):
        return "const"
    raise ValueError("a decoder_cross output does not follow the batch in a known way")


class MangaOcrOnnx:
    is_onnx = True
    cross = step = None          # split decoder sessions (None: downloaded decoder)
    carried, kinds = (), ()      # tensors handed from cross to step, and how each follows the batch
    past_names, past_shapes, step_outputs = (), (), None   # self-attention cache (decoder_cached)
    enc_batch = 1                # crops per encoder run
    offload = None               # core.offload.EncoderOffload: the encoder on the integrated GPU

    def __init__(self, model_dir: str = MODEL_DIR, providers=None):
        import onnxruntime as ort
        self.model_dir = model_dir
        providers = providers or ["CPUExecutionProvider"]
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            from core import cpu_budget
            from core.hardware import ort_quiet_threads, ort_threads
            # OCR runs next to LaMa: it gets the extraction share of the cores, not all of them
            ort_threads(ort_quiet_threads(opts), "MANGA_OCR_THREADS",
                        cpu_budget.share("extract_threads", 0) if list(providers)[:1] == ["CPUExecutionProvider"] else 0)
        except ImportError:
            pass
        self.int8 = self._model_file("encoder_model").endswith("_int8.onnx")
        try:
            self._open(ort, opts, providers)
        except Exception:
            if not self.int8:
                raise
            self.int8 = False                      # unusable int8 copy: use the fp32 files
            self._open(ort, opts, providers)
        self.providers = self.encoder.get_providers()
        on_cpu = self.providers[:1] == ["CPUExecutionProvider"]
        # CPU: one crop per encoder run is fastest (see top); a GPU wants the whole batch at once
        self.enc_batch = max(1, int(os.getenv("MANGA_OCR_ENC_BATCH", "1" if on_cpu else "64")))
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
        if on_cpu:
            try:        # the encoder may move to the idle integrated GPU once it proved itself (core.offload)
                from core import offload
                self.offload = offload.manga_encoder(model_dir)
            except Exception as e:
                logger.warning(f"[MangaOCR] encoder stays on the CPU ({e})")

    def close(self):
        """Release what lives outside this object (the adapter child process)."""
        offload, self.offload = self.offload, None
        if offload is not None:
            offload.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _encode_cpu(self, x):
        eb = max(1, self.enc_batch)
        return np.concatenate([self.encoder.run(None, {"pixel_values": x[i:i + eb]})[0] for i in range(0, len(x), eb)])

    def _model_file(self, stem):
        int8 = os.path.join(self.model_dir, stem + "_int8.onnx")
        if os.getenv("MANGA_OCR_INT8", "1") != "0" and os.path.isfile(int8):
            return int8
        return os.path.join(self.model_dir, stem + ".onnx")

    def _open(self, ort, opts, providers):
        suffix = "_int8.onnx" if self.int8 else ".onnx"
        enc = ort.InferenceSession(os.path.join(self.model_dir, "encoder_model" + suffix), opts, providers=providers)
        if "pixel_values" not in {i.name for i in enc.get_inputs()}:
            raise ValueError(f"unexpected inputs in {suffix} MangaOCR model")
        self.encoder, self.decoder = enc, None
        self.cross = self.step = None
        if os.getenv("MANGA_OCR_SPLIT", "1") != "0":
            try:
                self._open_split(ort, opts, providers, suffix)
            except Exception as e:
                self.cross = self.step = None
                logger.warning(f"[MangaOCR] split decoder not used ({e}); the downloaded decoder is used")
        if self.step is None:                      # the split pair replaces the downloaded decoder
            dec = ort.InferenceSession(os.path.join(self.model_dir, "decoder_model" + suffix), opts, providers=providers)
            if not {"input_ids", "encoder_hidden_states"} <= {i.name for i in dec.get_inputs()}:
                raise ValueError(f"unexpected inputs in {suffix} MangaOCR model")
            self.decoder = dec

    def _open_split(self, ort, opts, providers, suffix):
        """Use decoder_cross / decoder_step (optimize_models.py) when both exist."""
        cross_p = os.path.join(self.model_dir, "decoder_cross" + suffix)
        step_p = os.path.join(self.model_dir, "decoder_step" + suffix)
        if not (os.path.isfile(cross_p) and os.path.isfile(step_p)):
            return
        cross = ort.InferenceSession(cross_p, opts, providers=providers)
        carried = [o.name for o in cross.get_outputs()]
        step, past = None, []
        cached_p = os.path.join(self.model_dir, "decoder_cached" + suffix)
        # zero-length cache tensors at step 0: kept off GPU providers
        if os.getenv("MANGA_OCR_KV_CACHE", "1") != "0" and os.path.isfile(cached_p) \
                and list(providers)[:1] == ["CPUExecutionProvider"]:
            try:
                step = ort.InferenceSession(cached_p, opts, providers=providers)
                past = [i for i in step.get_inputs() if i.name.startswith("past_")]
                outs = [o.name for o in step.get_outputs()]
                if not past or {i.name for i in step.get_inputs()} != set(carried) | {"input_ids", "position_ids"} | {i.name for i in past} \
                        or set(outs) != {"logits"} | {i.name.replace("past_", "present_") for i in past}:
                    raise ValueError("unexpected inputs / outputs")
            except Exception as e:
                logger.warning(f"[MangaOCR] decoder_cached not used ({e})")
                step, past = None, []
        if step is None:
            step = ort.InferenceSession(step_p, opts, providers=providers)
            if {i.name for i in step.get_inputs()} != set(carried) | {"input_ids"}:
                raise ValueError("decoder_cross / decoder_step do not belong together")
        self.past_names = tuple(i.name for i in past)
        # shape of an empty cache: (batch, heads, size, 0 tokens) / (batch, heads, 0 tokens, size)
        self.past_shapes = tuple(tuple(None if d == "batch" else 0 if isinstance(d, str) else d for d in i.shape) for i in past)
        self.step_outputs = ["logits"] + [n.replace("past_", "present_") for n in self.past_names] if past else None
        shape = self.encoder.get_outputs()[0].shape
        seq, dim = (shape[1], shape[2]) if len(shape) == 3 and all(isinstance(d, int) for d in shape[1:]) else (197, 768)
        probe = [cross.run(None, {"encoder_hidden_states": np.zeros((b, seq, dim), dtype=np.float32)}) for b in (2, 3)]
        self.kinds = tuple(_carried_kind(a, b) for a, b in zip(*probe))
        self.cross, self.step, self.carried = cross, step, tuple(carried)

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

    def _memory(self, hidden):
        """What the decoder reads from the image: the encoder output, or (split decoder) the
        cross-attention tensors computed from it once."""
        if self.step is None:
            return hidden
        carried = self.cross.run(None, {"encoder_hidden_states": hidden})
        if not self.past_names:
            return carried
        n = hidden.shape[0]
        return [carried, [np.zeros([n if d is None else d for d in shape], dtype=np.float32) for shape in self.past_shapes]]

    def _take(self, mem, rows):
        """The given batch rows of `mem` (finished lines leave the batch; beams repeat a row)."""
        if self.step is None:
            return mem[rows]
        if self.past_names:
            carried, past = mem
            return [self._take_carried(carried, rows), [p[rows] for p in past]]
        return self._take_carried(mem, rows)

    def _take_carried(self, mem, rows):
        out = []
        for t, kind in zip(mem, self.kinds):
            if kind == "rows":
                out.append(t[rows])
            elif kind == "count":
                out.append(np.full(t.shape, len(rows), dtype=t.dtype))
            else:
                out.append(t)
        return out

    def _decode_step(self, ids, mem):
        if self.step is None:
            logits = self.decoder.run(None, {"input_ids": ids, "encoder_hidden_states": mem})[0][:, -1, :]
        elif self.past_names:
            carried, past = mem
            feeds = dict(zip(self.carried, carried))
            feeds.update(zip(self.past_names, past))
            feeds["input_ids"] = ids[:, -1:]                                   # only the new token
            feeds["position_ids"] = np.array([[ids.shape[1] - 1]], dtype=np.int64)
            out = self.step.run(self.step_outputs, feeds)
            mem[1] = out[1:]                                                   # cache grows by one token
            logits = out[0][:, -1, :]
        else:
            feeds = dict(zip(self.carried, mem))
            feeds["input_ids"] = ids
            logits = self.step.run(None, feeds)[0][:, -1, :]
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
        hid = self._take(self._memory(hidden), np.repeat(np.arange(B), K))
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
            if self.past_names:
                hid = self._take(hid, rows)        # the cache follows the beams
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
        mem = self._memory(hidden)
        ids = np.full((n, 1), self.start_id, dtype=np.int64)
        for _ in range(MAX_NEW_TOKENS):
            logp = self._decode_step(ids, mem)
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
            if len(keep) < len(active):
                mem = self._take(mem, keep)
            active = active[keep]
        return seqs

    def batch(self, images) -> list:
        if not images:
            return []
        x = np.stack([self.preprocess(im) for im in images]).astype(np.float32)
        with self.lock, _model_gate():
            hidden = self.offload.encode(x, self._encode_cpu) if self.offload is not None else self._encode_cpu(x)
            seqs = self._beam_search(hidden) if self.num_beams > 1 else self._greedy(hidden)
        return [self.decode_ids(seq) for seq in seqs]

    def __call__(self, img: Image.Image) -> str:
        return self.batch([img])[0]
