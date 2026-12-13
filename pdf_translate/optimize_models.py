#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One-time model optimizer (needs the `onnx` package only here, not at run time).

    uv run --with onnx --with onnxconverter-common python pdf_translate/optimize_models.py
    (setup_models.ps1 runs it; without onnxconverter-common only the half-precision copy is skipped)

Writes faster copies next to the downloaded models; the app uses them when they exist and
keeps working without them. Nothing is retrained or quantized: outputs stay the same.

comic-text-detector (data/models/onnx/):
  comic-text-detector.opt.onnx          the unused DBNet line head ('det' output) removed
  comic-text-detector.opt-<H>x<W>.onnx  same graph for a rectangular input, so a portrait page
                                        is not padded to 1024x1024 (weights shared through
                                        comic-text-detector.opt.data)
LaMa (data/models/onnx/):
  lama_dyn.onnx                         lama_fp32.onnx with a free input height / width (the
                                        graph itself never needed 512x512). The renderer then
                                        uses a small window for a small region.
MangaOCR (data/models/manga-ocr-onnx/):
  decoder_cross[_int8].onnx             cross-attention keys / values of the image, run once
  decoder_step[_int8].onnx              one decoding step that takes them as inputs
                                        (the original decoder recomputed them every token)
  decoder_cached[_int8].onnx            the same step with a self-attention cache: it reads one
                                        new token per call, not the whole line again
  encoder_model_fp16.onnx               half-precision copy of the encoder for a DirectML adapter
                                        (core.offload). Only written on a computer that has such
                                        an adapter (or with --all); the adapter child process
                                        uses it only if its output matches the full model there.

Measured on 4 CPU cores (2026-12-11): detector 1.14 s -> 0.89 s (pruned) -> ~0.66 s (1024x768);
MangaOCR decoder ~45% less time per line (split), ~3x fewer ms per step with the cache;
LaMa 512x512 2.7 s, 384x384 1.5 s, 256x256 0.7 s per call.
"""
import math
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.join(BASE, "data", "models", "onnx")
MOCR_DIR = os.path.join(BASE, "data", "models", "manga-ocr-onnx")

DET_SRC = "comic-text-detector.onnx"
DET_OPT = "comic-text-detector.opt.onnx"
DET_DATA = "comic-text-detector.opt.data"
DET_FULL = 1024                       # the model's own square input
DET_STEP = 64                         # input sides must be multiples of 64 (the seg UNet halves 6 times)
DET_MIN_SIDE = 640
DET_STRIDES = (8, 16, 32)


def det_variant_name(h: int, w: int) -> str:
    return f"comic-text-detector.opt-{h}x{w}.onnx"


def det_sides():
    return list(range(DET_MIN_SIDE, DET_FULL, DET_STEP))


def _fresh(dst: str, src: str) -> bool:
    """dst exists and is not older than src."""
    return os.path.isfile(dst) and os.path.getmtime(dst) >= os.path.getmtime(src)


def _replace(tmp: str, dst: str):
    os.replace(tmp, dst)


def _session(path):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


# ── comic-text-detector ───────────────────────────────────────────────────────
def prune_outputs(model, keep):
    """Keep only the graph outputs in `keep` and drop every node / weight that fed the others."""
    g = model.graph
    outs = [o for o in g.output if o.name in keep]
    if len(outs) != len(keep):
        raise ValueError(f"outputs {sorted(keep)} not all in model ({[o.name for o in g.output]})")
    needed = set(keep)
    nodes = []
    for n in reversed(g.node):
        if any(o in needed for o in n.output):
            nodes.append(n)
            needed.update(n.input)
    nodes.reverse()
    inits = [i for i in g.initializer if i.name in needed]
    del g.output[:]
    g.output.extend(outs)
    del g.node[:]
    g.node.extend(nodes)
    del g.initializer[:]
    g.initializer.extend(inits)
    del g.value_info[:]
    return model


def _grid_side(shape):
    """Side g of a YOLO grid constant (1, 3, g, g, 2), else 0."""
    if len(shape) == 5 and shape[0] == 1 and shape[2] == shape[3] and shape[4] == 2 \
            and shape[2] in [DET_FULL // s for s in DET_STRIDES]:
        return shape[2]
    return 0


def rect_variant(model, grids: dict, h: int, w: int):
    """Turn the square 1024 graph into a fixed h x w one: input size, the YOLO head's reshape
    targets and its grid / anchor constants (top-left part of the square ones)."""
    from onnx import numpy_helper
    g = model.graph
    inp = g.input[0].type.tensor_type.shape.dim
    inp[2].dim_value, inp[3].dim_value = h, w
    for o in g.output:
        for d in o.type.tensor_type.shape.dim:
            d.ClearField("dim_value")
            d.ClearField("dim_param")
    del g.value_info[:]
    n_grid = n_shape = 0
    for idx, init in enumerate(g.initializer):
        if init.name in grids:
            a = grids[init.name]
            s = DET_FULL // a.shape[2]
            g.initializer[idx].CopyFrom(numpy_helper.from_array(
                np.ascontiguousarray(a[:, :, :h // s, :w // s, :]), init.name))
            n_grid += 1
        elif init.data_type == 7 and list(init.dims) == [5] and not init.external_data:
            v = numpy_helper.to_array(init)
            if v[0] == 1 and v[3] == v[4] and v[3] in [DET_FULL // s for s in DET_STRIDES]:
                s = DET_FULL // int(v[3])
                g.initializer[idx].CopyFrom(numpy_helper.from_array(
                    np.array([v[0], v[1], v[2], h // s, w // s], dtype=np.int64), init.name))
                n_shape += 1
    if n_grid != 2 * len(DET_STRIDES) or n_shape != len(DET_STRIDES):
        raise ValueError(f"unexpected YOLO head ({n_grid} grids, {n_shape} reshapes)")
    return model


def optimize_detector(onnx_dir: str = ONNX_DIR, force: bool = False, log=print) -> bool:
    import onnx
    from onnx import numpy_helper
    src = os.path.join(onnx_dir, DET_SRC)
    opt = os.path.join(onnx_dir, DET_OPT)
    if not os.path.isfile(src):
        log(f"  skip  {DET_SRC} not found")
        return False
    shapes = [(DET_FULL, s) for s in det_sides()] + [(s, DET_FULL) for s in det_sides()]
    done = _fresh(opt, src) and os.path.isfile(os.path.join(onnx_dir, DET_DATA)) and \
        all(_fresh(os.path.join(onnx_dir, det_variant_name(h, w)), src) for h, w in shapes)
    if done and not force:
        log(f"  ok    {DET_OPT} (+{len(shapes)} rectangular sizes)")
        return True

    model = onnx.load(src)
    in_shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    if in_shape != [1, 3, DET_FULL, DET_FULL] or "det" not in {o.name for o in model.graph.output}:
        log(f"  skip  {DET_SRC}: not the expected model (input {in_shape})")
        return False
    prune_outputs(model, ["blk", "seg"])
    grids = {i.name: numpy_helper.to_array(i).copy() for i in model.graph.initializer if _grid_side(list(i.dims))}
    for i in model.graph.initializer:            # small int64 tensors (reshape targets) stay inline
        if i.data_type == 7 and not i.raw_data:
            i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i), i.name))

    tmp_data = DET_DATA + ".part"
    for stale in (os.path.join(onnx_dir, tmp_data),):
        if os.path.exists(stale):
            os.remove(stale)
    onnx.save_model(model, opt + ".part", save_as_external_data=True, all_tensors_to_one_file=True,
                    location=tmp_data, size_threshold=4096)
    # the graph must point at the final data file name
    square = onnx.load(opt + ".part", load_external_data=False)
    for i in square.graph.initializer:
        for e in i.external_data:
            if e.key == "location":
                e.value = DET_DATA
    _replace(os.path.join(onnx_dir, tmp_data), os.path.join(onnx_dir, DET_DATA))
    onnx.save_model(square, opt + ".part")
    _replace(opt + ".part", opt)

    # same blk / seg as the original
    x = np.random.default_rng(0).random((1, 3, DET_FULL, DET_FULL), dtype=np.float32)
    ref = _session(src).run(["blk", "seg"], {"images": x})
    got = _session(opt).run(None, {"images": x})
    if not all(np.allclose(a, b, atol=1e-3) for a, b in zip(ref, got)):
        os.remove(opt)
        raise RuntimeError("pruned detector differs from the original")
    log(f"  made  {DET_OPT} (same blk / seg outputs, 'det' head removed)")

    for h, w in shapes:
        var = onnx.load(opt, load_external_data=False)
        rect_variant(var, grids, h, w)
        dst = os.path.join(onnx_dir, det_variant_name(h, w))
        onnx.save_model(var, dst + ".part")
        _replace(dst + ".part", dst)
    # one size checked against the square model on a top-left aligned image: same output
    # shapes, and the YOLO grid lines up (box centres of the shared cells agree)
    h, w = DET_FULL, 768
    img = np.zeros((1, 3, DET_FULL, DET_FULL), dtype=np.float32)
    img[:, :, :, :w] = x[:, :, :, :w]
    blk_sq = _session(opt).run(["blk"], {"images": img})[0]
    blk_r, seg_r = _session(os.path.join(onnx_dir, det_variant_name(h, w))).run(None, {"images": img[:, :, :h, :w]})
    n_exp = 3 * sum((h // s) * (w // s) for s in DET_STRIDES)
    if blk_r.shape != (1, n_exp, 7) or seg_r.shape != (1, 1, h, w):
        raise RuntimeError(f"rectangular detector has wrong output shapes {blk_r.shape} {seg_r.shape}")
    g = DET_FULL // DET_STRIDES[0]
    lvl_sq = blk_sq[0, :3 * g * g].reshape(3, g, g, 7)[:, :, : w // 16, :2]
    lvl_r = blk_r[0, :3 * g * (w // DET_STRIDES[0])].reshape(3, g, w // DET_STRIDES[0], 7)[:, :, : w // 16, :2]
    if not np.isfinite(blk_r).all() or np.abs(lvl_sq - lvl_r).max() > DET_STRIDES[0]:
        raise RuntimeError("rectangular detector differs from the square one")
    log(f"  made  {len(shapes)} rectangular sizes (comic-text-detector.opt-<H>x<W>.onnx)")
    return True


# ── LaMa ──────────────────────────────────────────────────────────────────────
LAMA_SRC = "lama_fp32.onnx"
LAMA_DYN = "lama_dyn.onnx"


def free_input_size(model) -> int:
    """Declare height / width of every 4-D graph input as free. Returns how many inputs changed."""
    n = 0
    for i in model.graph.input:
        dims = i.type.tensor_type.shape.dim
        if len(dims) == 4:
            for d, name in ((dims[2], "height"), (dims[3], "width")):
                d.ClearField("dim_value")
                d.dim_param = name
            n += 1
    for o in model.graph.output:
        for d in list(o.type.tensor_type.shape.dim)[2:]:
            d.ClearField("dim_value")
    del model.graph.value_info[:]
    return n


def optimize_lama(onnx_dir: str = ONNX_DIR, force: bool = False, log=print) -> bool:
    import onnx
    import onnxruntime as ort
    src, dst = os.path.join(onnx_dir, LAMA_SRC), os.path.join(onnx_dir, LAMA_DYN)
    if not os.path.isfile(src):
        log(f"  skip  {LAMA_SRC} not found")
        return False
    if _fresh(dst, src) and not force:
        log(f"  ok    {LAMA_DYN}")
        return True
    model = onnx.load(src)
    if free_input_size(model) != 2:
        log(f"  skip  {LAMA_SRC}: expected an image and a mask input")
        return False
    onnx.save_model(model, dst + ".part")
    del model
    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL     # as the renderer loads it
        old = ort.InferenceSession(src, opts, providers=["CPUExecutionProvider"])
        new = ort.InferenceSession(dst + ".part", opts, providers=["CPUExecutionProvider"])
        names = {len(i.shape) > 1 and i.shape[1] == 3: i.name for i in old.get_inputs()}   # True: image, False: mask
        rng = np.random.default_rng(0)

        def feeds(h, w):
            mask = np.zeros((1, 1, h, w), dtype=np.float32)
            mask[:, :, h // 3: h // 2, w // 3: 2 * w // 3] = 1.0
            return {names[True]: rng.random((1, 3, h, w), dtype=np.float32) * (1 - mask), names[False]: mask}
        f = feeds(512, 512)
        if np.abs(old.run(None, f)[0] - new.run(None, f)[0]).max() > 1e-3:
            raise RuntimeError("512x512 output differs from the original")
        small = new.run(None, feeds(256, 288))[0]
        if small.shape != (1, 3, 256, 288) or not np.isfinite(small).all():
            raise RuntimeError(f"256x288 window gives {small.shape}")
    except Exception as e:
        os.remove(dst + ".part")
        log(f"  skip  {LAMA_DYN}: {e}")
        return False
    _replace(dst + ".part", dst)
    log(f"  made  {LAMA_DYN} (same output at 512x512; smaller windows allowed)")
    return True


# ── MangaOCR decoder ──────────────────────────────────────────────────────────
def split_decoder(model):
    """Split decoder(input_ids, encoder_hidden_states) into
        cross(encoder_hidden_states) -> tensors that depend on the image only
        step(input_ids, those tensors) -> logits
    Returns (cross_model, step_model, names of the tensors passed between them)."""
    import onnx
    from onnx.utils import Extractor
    g = model.graph
    dep_ids, dep_enc = {"input_ids"}, {"encoder_hidden_states"}
    for n in g.node:                                   # nodes are in topological order
        if any(i in dep_ids for i in n.input):
            dep_ids.update(n.output)
        if any(i in dep_enc for i in n.input):
            dep_enc.update(n.output)
    carried = []
    for n in g.node:
        if any(o in dep_ids for o in n.output):
            for i in n.input:
                if i in dep_enc and i not in dep_ids and i not in carried:
                    carried.append(i)
    if not carried or "encoder_hidden_states" in carried:
        raise ValueError("decoder cannot be split (no image-only tensors found)")
    ex = Extractor(onnx.shape_inference.infer_shapes(model))
    cross = ex.extract_model(["encoder_hidden_states"], carried)
    step = ex.extract_model(["input_ids"] + carried, ["logits"])
    return cross, step, carried


def cache_decoder(step, heads: int, size: int):
    """Give the step decoder a self-attention cache: it then reads ONE new token per call
    instead of the whole line.
        new inputs   position_ids (1, 1) and, per layer, past_k_<n> / past_v_<n>
        new outputs  present_k_<n> / present_v_<n>  (feed them back as past_* on the next call)
    heads / size: attention heads and head size (shape of the cached tensors).
    `step` is modified in place. Returns the number of layers."""
    import re
    from onnx import helper, TensorProto
    g = step.graph
    layers = {}
    for n in g.node:
        m = re.search(r"/layer\.(\d+)/attention/self/(MatMul|MatMul_1)$", n.name)
        if m and n.op_type == "MatMul":
            layers.setdefault(int(m.group(1)), {})["k" if m.group(2) == "MatMul" else "v"] = n
    slices = [n for n in g.node if n.op_type == "Slice" and n.name.endswith("/embeddings/Slice")]
    if not layers or any(set(v) != {"k", "v"} for v in layers.values()) or len(slices) != 1:
        raise ValueError("decoder self-attention / position lookup not found")
    # positions: the graph sliced [0:T] of a constant; the caller now says which position it is
    pos_out = slices[0].output[0]
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == pos_out:
                n.input[i] = "position_ids"
    g.input.append(helper.make_tensor_value_info("position_ids", TensorProto.INT64, [1, 1]))
    nodes = list(g.node)
    for idx in sorted(layers):
        for kind, axis in (("k", 3), ("v", 2)):
            node = layers[idx][kind]
            cur, past, present = node.input[1], f"past_{kind}_{idx}", f"present_{kind}_{idx}"
            shape = ["batch", heads, size, "past"] if kind == "k" else ["batch", heads, "past", size]
            concat = helper.make_node("Concat", [past, cur], [present], axis=axis, name=f"/cache/{present}")
            node.input[1] = present
            nodes.insert(next(i for i, x in enumerate(nodes) if x is node), concat)
            g.input.append(helper.make_tensor_value_info(past, TensorProto.FLOAT, shape))
            g.output.append(helper.make_tensor_value_info(present, TensorProto.FLOAT, None))
    del g.node[:]
    g.node.extend(nodes)
    for o in g.output:
        if o.name == "logits":
            for d in o.type.tensor_type.shape.dim:
                d.ClearField("dim_value")
                d.ClearField("dim_param")
    prune_outputs(step, [o.name for o in g.output])
    return len(layers)


def _check_cached(src, cross_p, cached_p, carried, exact: bool):
    """Feed the same tokens to the downloaded decoder and to the cached one, token by token."""
    rng = np.random.default_rng(1)
    hid = rng.standard_normal((2, 197, 768)).astype(np.float32)
    ids = rng.integers(5, 6000, (2, 6)).astype(np.int64)
    full, cached = _session(src), _session(cached_p)
    feeds = dict(zip(carried, _session(cross_p).run(carried, {"encoder_hidden_states": hid})))
    outs = [o.name for o in cached.get_outputs()]
    for i in cached.get_inputs():
        if i.name.startswith("past_"):
            feeds[i.name] = np.zeros([2 if isinstance(d, str) and d == "batch" else 0 if isinstance(d, str) else d
                                      for d in i.shape], dtype=np.float32)
    for t in range(ids.shape[1]):
        ref = full.run(None, {"input_ids": ids[:, :t + 1], "encoder_hidden_states": hid})[0][:, -1]
        res = cached.run(outs, dict(feeds, input_ids=ids[:, t:t + 1], position_ids=np.array([[t]], dtype=np.int64)))
        for name, value in zip(outs[1:], res[1:]):
            feeds[name.replace("present_", "past_")] = value
        diff = np.abs(ref - res[0][:, -1])
        # int8: value ranges are measured per call, so the cached steps differ a little
        if diff.max() > (1e-3 if exact else 2.0) or diff.mean() > (1e-3 if exact else 0.25):
            raise RuntimeError(f"cached decoder differs from the original (step {t}: max {diff.max():.3f})")


def optimize_manga_decoder(model_dir: str = MOCR_DIR, force: bool = False, log=print) -> bool:
    import onnx
    ok = False
    for suffix in ("_int8", ""):
        src = os.path.join(model_dir, f"decoder_model{suffix}.onnx")
        cross_p = os.path.join(model_dir, f"decoder_cross{suffix}.onnx")
        step_p = os.path.join(model_dir, f"decoder_step{suffix}.onnx")
        cached_p = os.path.join(model_dir, f"decoder_cached{suffix}.onnx")
        if not os.path.isfile(src):
            continue
        if _fresh(cross_p, src) and _fresh(step_p, src) and _fresh(cached_p, src) and not force:
            log(f"  ok    decoder_cross{suffix}.onnx + decoder_step{suffix}.onnx + decoder_cached{suffix}.onnx")
            ok = True
            continue
        try:
            cross, step, carried = split_decoder(onnx.load(src))
            onnx.save_model(cross, cross_p + ".part")
            onnx.save_model(step, step_p + ".part")
            rng = np.random.default_rng(0)
            hid = rng.standard_normal((3, 197, 768)).astype(np.float32)
            ids = rng.integers(5, 6000, (3, 6)).astype(np.int64)
            ref = _session(src).run(None, {"input_ids": ids, "encoder_hidden_states": hid})[0]
            feeds = dict(zip(carried, _session(cross_p + ".part").run(carried, {"encoder_hidden_states": hid})))
            # cross-attention keys are (batch, heads, head size, image tokens): same heads / size as self-attention
            heads, size = next((v.shape[1], next(d for d in v.shape[2:] if d != hid.shape[1]))
                               for v in feeds.values() if v.ndim == 4 and v.shape[1] > 1)
            feeds["input_ids"] = ids
            got = _session(step_p + ".part").run(None, feeds)[0]
            if not np.allclose(ref, got, atol=1e-3) or not np.array_equal(ref.argmax(-1), got.argmax(-1)):
                raise RuntimeError("split decoder differs from the original")
            _replace(cross_p + ".part", cross_p)
            _replace(step_p + ".part", step_p)
            log(f"  made  decoder_cross{suffix}.onnx + decoder_step{suffix}.onnx (same logits)")
            ok = True
            try:
                cache_decoder(step, int(heads), int(size))
                onnx.save_model(step, cached_p + ".part")
                _check_cached(src, cross_p, cached_p + ".part", carried, exact=not suffix)
                _replace(cached_p + ".part", cached_p)
                log(f"  made  decoder_cached{suffix}.onnx (one new token per step)")
            except Exception as e:
                if os.path.exists(cached_p + ".part"):
                    os.remove(cached_p + ".part")
                log(f"  skip  decoder_cached{suffix}.onnx: {e}")
        except Exception as e:
            for p in (cross_p + ".part", step_p + ".part"):
                if os.path.exists(p):
                    os.remove(p)
            log(f"  skip  decoder_model{suffix}.onnx: {e}")
    return ok


ENC_SRC = "encoder_model.onnx"
ENC_FP16 = "encoder_model_fp16.onnx"


def half_precision_copy(model):
    """The model with float16 weights and float32 inputs / outputs. Needs onnxconverter-common."""
    from onnxconverter_common import float16
    return float16.convert_float_to_float16(model, keep_io_types=True, disable_shape_infer=True)


def _adapter_wanted() -> bool:
    try:
        sys.path.insert(0, BASE)
        from core import offload
        return bool(offload.encoder_device())
    except Exception:
        return False


def optimize_manga_encoder(model_dir: str = MOCR_DIR, force: bool = False, log=print, wanted=None) -> bool:
    import onnx
    src, dst = os.path.join(model_dir, ENC_SRC), os.path.join(model_dir, ENC_FP16)
    if not os.path.isfile(src):
        log(f"  skip  {ENC_SRC} not found")
        return False
    if _fresh(dst, src) and not force:
        log(f"  ok    {ENC_FP16}")
        return True
    if not (_adapter_wanted() if wanted is None else wanted):
        log(f"  skip  {ENC_FP16}: no second (integrated) GPU for it here")
        return False
    try:
        half = half_precision_copy(onnx.load(src))
    except ImportError:
        log(f"  skip  {ENC_FP16}: add  --with onnxconverter-common  to the uv command")
        return False
    try:
        onnx.save_model(half, dst + ".part")
        del half
        x = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
        ref = _session(src).run(None, {"pixel_values": x})[0]
        try:
            got = _session(dst + ".part").run(None, {"pixel_values": x})[0]
        except Exception:
            got = None                      # this onnxruntime has no half-precision kernels on the CPU
        if got is not None:
            a, b = ref.ravel().astype(np.float64), got.ravel().astype(np.float64)
            if not np.isfinite(b).all() or float(a @ b) / float(np.linalg.norm(a) * np.linalg.norm(b)) < 0.999:
                raise RuntimeError("output differs from the full-precision encoder")
        _replace(dst + ".part", dst)
        log(f"  made  {ENC_FP16} ({'same output' if got is not None else 'not checked here: the adapter checks it'})")
        return True
    except Exception as e:
        if os.path.exists(dst + ".part"):
            os.remove(dst + ".part")
        log(f"  skip  {ENC_FP16}: {e}")
        return False


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    force = "--force" in args
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("The 'onnx' package is needed:  uv run --with onnx python pdf_translate/optimize_models.py")
        return 1
    print("[optimize] speech-bubble detector")
    optimize_detector(force=force)
    print("[optimize] LaMa")
    optimize_lama(force=force)
    print("[optimize] MangaOCR decoder")
    optimize_manga_decoder(force=force)
    print("[optimize] MangaOCR encoder (half precision, for the integrated GPU)")
    optimize_manga_encoder(force=force, wanted=True if "--all" in args else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
