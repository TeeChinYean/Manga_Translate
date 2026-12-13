"""Which device runs each model fastest on this computer: the CPU or a DirectML adapter.

A laptop often has an integrated GPU that sits idle while the CPU does detection / OCR / LaMa and
the NVIDIA card is full with the LLM. This measures the same model on each device, checks that
the output is the same, and (when the web app is running) repeats it while the LLM translates.

Run:      bench_devices.bat          (or: python test/bench_devices.py [--all])
Inputs:   pdf_translate/data/bench/  detector_inputs.npz, crop_*.png  (real pages, not in git)
Result:   pdf_translate/data/bench/result.json  + a short table on screen
--all also measures the NVIDIA adapter (it shares its memory with the LLM; skipped by default).
"""
import base64
import glob
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np

import helpers

BENCH = os.path.join(helpers.REPO, "pdf_translate", "data", "bench")
MODELS = os.path.join(helpers.REPO, "pdf_translate", "data", "models")
RESULT = os.path.join(BENCH, "result.json")
APP = "http://127.0.0.1:%s" % os.getenv("PORT", "8000")
TINY = base64.b64decode("CAg6PQoOCgF4CgF4EgF5IgNBZGQSAXRaEwoBeBIOCgwIARIICgIIAQoCCARiEwoBeRIOCgwIARIICgIIAQoCCARCBAoAEA0=")
result = {}


def save():
    os.makedirs(BENCH, exist_ok=True)
    with open(RESULT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


def step(name, fn):
    """Run one part; an error is recorded and the next part still runs."""
    print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
    try:
        result[name] = fn()
    except Exception as e:
        result[name] = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
        print("    failed:", result[name]["error"][:150], flush=True)
    save()
    return result[name]


def run_cmd(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout or ""
    except Exception:
        return ""


def nvidia_used_mb():
    out = run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).strip()
    return int(out.splitlines()[0]) if out[:1].isdigit() else None


def adapters():
    ps = "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.AdapterRAM }"
    return [line.strip() for line in run_cmd(["powershell", "-NoProfile", "-Command", ps]).splitlines() if line.strip()]


def providers(device):
    if device == "cpu":
        return ["CPUExecutionProvider"]
    return [("DmlExecutionProvider", {"device_id": int(device.split(":")[1])}), "CPUExecutionProvider"]


def options(ort, device, threads=0, no_graph_opt=False):
    o = ort.SessionOptions()
    if device == "cpu":
        if threads:
            o.intra_op_num_threads = threads
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")     # as the app does
    else:
        o.enable_mem_pattern = False                                             # DirectML needs both
        o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    if no_graph_opt:
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return o


def session(ort, path, device, **kw):
    s = ort.InferenceSession(path, options(ort, device, **kw), providers=providers(device))
    if device != "cpu" and s.get_providers()[0] != "DmlExecutionProvider":
        raise RuntimeError(f"session fell back to {s.get_providers()[0]}")
    return s


def timed(fn, warm=2, runs=6):
    t = time.perf_counter()
    out = fn()
    first = time.perf_counter() - t
    for _ in range(warm - 1):
        fn()
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return {"first_s": round(first, 3), "median_s": round(statistics.median(times), 4), "min_s": round(min(times), 4)}, out


def probe():
    """Child process: which DirectML device ids exist, and which one is the NVIDIA card."""
    import onnxruntime as ort
    found = []
    for k in range(4):
        before = nvidia_used_mb()
        try:
            s = session(ort, TINY, f"dml:{k}")
            s.run(None, {"x": np.ones((1, 4), np.float32)})
        except Exception as e:
            found.append({"device": f"dml:{k}", "error": str(e)[:200]})
            break
        after = nvidia_used_mb()
        listed = str(os.getpid()) in run_cmd(["nvidia-smi"])
        delta = (after - before) if None not in (before, after) else None
        found.append({"device": f"dml:{k}", "nvidia_mb_delta": delta, "listed_by_nvidia_smi": listed,
                      "nvidia": bool(listed or (delta or 0) >= 20)})
        del s
    print("PROBE" + json.dumps(found))


def info():
    import onnxruntime as ort
    from core import cpu_budget
    out = run_cmd([sys.executable, os.path.abspath(__file__), "--probe"], timeout=120)
    line = next((ln for ln in out.splitlines() if ln.startswith("PROBE")), "PROBE[]")
    return {"onnxruntime": ort.__version__, "providers": ort.get_available_providers(), "adapters": adapters(),
            "cpus": os.cpu_count(), "cpu_plan": cpu_budget.plan(), "nvidia_used_mb": nvidia_used_mb(),
            "dml_devices": json.loads(line[5:])}


def diff(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return {"max_abs": round(float(np.abs(a - b).max()), 5), "mean_abs": round(float(np.abs(a - b).mean()), 6)}


def detector(devices, threads):
    import onnxruntime as ort
    data = np.load(os.path.join(BENCH, "detector_inputs.npz"))
    key = sorted(data.files)[0]
    path, pages = os.path.join(MODELS, "onnx", key.split("|")[1]), [data[k] for k in sorted(data.files)]
    out, ref = {"model": os.path.basename(path), "input": list(pages[0].shape), "cpu_threads": threads}, None
    for dev in devices:
        try:
            s = session(ort, path, dev, threads=threads)
            it = iter(range(10 ** 6))
            t, _ = timed(lambda: s.run(None, {"images": pages[next(it) % len(pages)]}))
            outs = s.run(None, {"images": pages[0]})
            if dev == "cpu":
                ref = outs
            else:        # outputs are probability maps / box scores: how many values land on the other side of 0.5
                t["vs_cpu"] = [dict(diff(o, r), flipped=int(((o > 0.5) != (r > 0.5)).sum()), values=int(o.size))
                               for o, r in zip(outs, ref)]
            out[dev] = t
            SESSIONS[("detector", dev)] = (s, pages)
        except Exception as e:
            out[dev] = {"error": str(e)[:300]}
        print("   ", dev, json.dumps(out[dev])[:160], flush=True)
    return out


def ocr(devices, threads):
    import onnxruntime as ort
    from PIL import Image
    from core.manga_ocr_onnx import MangaOcrOnnx
    crops = [Image.open(p).convert("RGB") for p in sorted(glob.glob(os.path.join(BENCH, "crop_*.png")))]
    chunks = [crops[i:i + 8] for i in range(0, len(crops), 8)]          # a page has about 8 boxes
    out, ref = {"crops": len(crops)}, None

    def measure(name, m):
        nonlocal ref
        run = lambda: [t for c in chunks for t in m.batch(c)]            # noqa: E731
        t, texts = timed(run, warm=1, runs=3)
        x = np.stack([m.preprocess(im) for im in crops]).astype(np.float32)
        eb = max(1, m.enc_batch)
        enc, _ = timed(lambda: [m.encoder.run(None, {"pixel_values": x[i:i + eb]}) for i in range(0, len(x), eb)], warm=1, runs=3)
        t.update(per_crop_ms=round(1000 * t["median_s"] / len(crops), 1), encoder_per_crop_ms=round(1000 * enc["median_s"] / len(crops), 1),
                 int8=bool(m.int8), enc_batch=eb, kv_cache=bool(m.past_names))
        if ref is None:
            ref = texts
        else:
            t["same_text"] = sum(a == b for a, b in zip(texts, ref))
            t["different"] = [[a, b] for a, b in zip(ref, texts) if a != b][:8]
        out[name] = t
        SESSIONS[("ocr", name)] = (m, chunks)
        print("   ", name, json.dumps({k: v for k, v in t.items() if k != "different"})[:200], flush=True)

    measure("cpu", MangaOcrOnnx())                                       # what the app uses now
    for dev in [d for d in devices if d != "cpu"]:
        try:        # encoder (the heavy part) on the adapter, the small cached decoder stays on the CPU
            m = MangaOcrOnnx()
            m.encoder = session(ort, os.path.join(m.model_dir, "encoder_model.onnx"), dev)
            names = {}
            for m.enc_batch in (1, 8):
                names[m.enc_batch] = f"{dev} encoder only, batch {m.enc_batch}"
                measure(names[m.enc_batch], m)
            m.enc_batch = min(names, key=lambda b: out[names[b]]["median_s"])     # under load: the faster one
            SESSIONS.pop(("ocr", names[9 - m.enc_batch]), None)
        except Exception as e:
            out[f"{dev} encoder only"] = {"error": str(e)[:300]}
        try:        # everything on the adapter (full-precision files, no cache: the app's GPU path)
            os.environ["MANGA_OCR_INT8"] = "0"
            measure(f"{dev} whole model", MangaOcrOnnx(providers=providers(dev)))
        except Exception as e:
            out[f"{dev} whole model"] = {"error": str(e)[:300]}
        finally:
            os.environ.pop("MANGA_OCR_INT8", None)
    return out


def lama(devices, threads):
    import onnxruntime as ort
    rng = np.random.default_rng(0)
    out = {"cpu_threads": threads}
    for name, side in (("lama_fp32.onnx", 512), ("lama_dyn.onnx", 512), ("lama_dyn.onnx", 256)):
        path = os.path.join(MODELS, "onnx", name)
        if not os.path.isfile(path):
            continue
        image = rng.random((1, 3, side, side), dtype=np.float32)
        mask = np.zeros((1, 1, side, side), np.float32)
        mask[:, :, side // 3: side // 2, side // 4: side // 2] = 1
        ref = None
        for dev in devices:
            key = f"{name} {side} {dev}"
            for no_opt in ((True,) if dev == "cpu" else (False, True)):     # the app loads LaMa without graph optimisation
                try:
                    s = session(ort, path, dev, threads=threads, no_graph_opt=no_opt)
                    t, y = timed(lambda: s.run(None, {"image": image, "mask": mask})[0], warm=1, runs=3)
                    if dev == "cpu":
                        ref = y
                    elif ref is not None:
                        t["vs_cpu"] = diff(y, ref)
                    out[key] = dict(t, graph_opt=not no_opt)
                    break
                except Exception as e:
                    out[key] = {"error": str(e)[:300], "graph_opt": not no_opt}
            print("   ", key, json.dumps(out[key])[:160], flush=True)
    return out


def llm_bench(requests=8, concurrency=2):
    req = urllib.request.Request(APP + "/api/v1/debug/llm_bench", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"requests": requests, "concurrency": concurrency}).encode())
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read().decode())


def under_load():
    """The LLM translating at the same time: does it slow down, does the adapter keep its speed?"""
    out = {"llm_alone": llm_bench()}
    print("    llm alone:", out["llm_alone"].get("tokens_per_second"), "tokens/s", flush=True)
    for (kind, name), (obj, inputs) in list(SESSIONS.items()):
        if kind == "ocr" and "whole model" in name:
            continue
        stop, times = threading.Event(), []

        def loop():
            i = 0
            while not stop.is_set():
                t = time.perf_counter()
                obj.run(None, {"images": inputs[i % len(inputs)]}) if kind == "detector" else obj.batch(inputs[i % len(inputs)])
                times.append(time.perf_counter() - t)
                i += 1
        worker = threading.Thread(target=loop)
        worker.start()
        try:
            llm = llm_bench()
        finally:
            stop.set()
            worker.join()
        per = statistics.median(times) if times else None
        if kind == "ocr" and per:
            per /= len(inputs[0])
        out[f"{kind} {name}"] = {"llm_tokens_per_second": llm.get("tokens_per_second"), "llm_failed": llm.get("failed"),
                                 "model_median_s": round(per, 4) if per else None, "runs": len(times)}
        print("   ", kind, name, json.dumps(out[f"{kind} {name}"]), flush=True)
    out["nvidia_used_mb_after"] = nvidia_used_mb()
    return out


SESSIONS = {}      # models kept open for the under-load part


def main():
    if "--probe" in sys.argv:
        return probe()
    print("Device benchmark. Takes a few minutes; please leave the computer alone meanwhile.\n", flush=True)
    result.clear()
    result["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    env = step("info", info)
    found = env.get("dml_devices", []) if isinstance(env, dict) else []
    print("    adapters:", env.get("adapters"), "\n    DirectML devices:", found, flush=True)
    devices = ["cpu"] + [d["device"] for d in found if "error" not in d and ("--all" in sys.argv or not d["nvidia"])]
    plan = env.get("cpu_plan") or {}
    if len(devices) == 1:
        print("\nNo DirectML adapter besides the NVIDIA card: nothing to compare (use --all to measure it anyway).")
    step("detector", lambda: detector(devices, plan.get("extract_threads", 0)))
    step("ocr", lambda: ocr(devices, plan.get("extract_threads", 0)))
    step("lama", lambda: lama(devices, plan.get("lama_threads", 0)))
    if len(devices) > 1:
        load = step("under_load", under_load)
        if "error" in load:
            print("    (start the web app first to measure with the LLM running)")
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save()
    print("\nDone. Result:", RESULT)


if __name__ == "__main__":
    main()
