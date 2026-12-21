"""LPBlur Studio -- a local GUI around the project's own enhancement pipeline.

Run it with one command, from this folder:

    python3 app.py

It starts a tiny HTTP server on 127.0.0.1 and opens the interface in the
browser. Nothing leaves the machine and no account is needed.

Everything the interface runs comes from ``pipeline/methods.py`` and
``pipeline/metrics.py``, which are byte-identical copies of ``src/methods.py``
and ``src/metrics.py`` in the repository, driven by ``pipeline/params.json``
(the tuned parameters written by ``src/tune.py``). No operator, parameter or
metric is added here. ``frames_for`` only calls those same functions with
smaller iteration counts or earlier stages of the same chain, so every frame
shown in the trace is a genuine intermediate of the real pipeline.
"""

import base64
import io
import json
import os
import random
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.join(HERE, "pipeline")
UI = os.path.join(HERE, "ui")
DEMO = os.path.join(HERE, "demo")
sys.path.insert(0, PIPE)

import methods  # noqa: E402  (pipeline/methods.py, verbatim)
import metrics  # noqa: E402  (pipeline/metrics.py, verbatim)

with open(os.path.join(PIPE, "params.json")) as fh:
    PARAMS = json.load(fh)
REGISTRY = methods.build_methods(PARAMS)

DATASET_ROOT = os.environ.get("LPBLUR_ROOT", "/tmp/lpblur/LPBlur")

with open(os.path.join(DEMO, "index.json")) as fh:
    DEMO_INDEX = json.load(fh)
DEMO_BY_KEY = {d["key"]: d for d in DEMO_INDEX}

# Short parameter captions, read straight from params.json.
P = PARAMS
PARAM_TEXT = {
    "hist_eq": "256-bin CDF mapping",
    "clahe": "grid %d\u00d7%d \u00b7 clip %.2f" % (P["clahe"]["grid"][0], P["clahe"]["grid"][1], P["clahe"]["clip_limit"]),
    "gamma": "\u03b3 = %.2f" % P["gamma"]["gamma"],
    "unsharp": "\u03c3 %.1f \u00b7 amount %.1f" % (P["unsharp"]["sigma"], P["unsharp"]["amount"]),
    "gaussian": "\u03c3 %.1f" % P["gaussian"]["sigma"],
    "median": "%d\u00d7%d window" % (P["median"]["size"], P["median"]["size"]),
    "wiener": "PSF L=%d \u00b7 \u03b8=%g\u00b0 \u00b7 K=%g" % (P["wiener"]["length"], P["wiener"]["angle"], P["wiener"]["K"]),
    "wiener_adaptive": "L \u2208 {%s} \u00b7 K=%g" % (",".join(str(x) for x in P["wiener_adaptive"]["lengths"]), P["wiener_adaptive"]["K"]),
    "retinex": "\u03c3 %.0f" % P["retinex"]["sigma"],
    "richardson_lucy": "PSF L=%d \u00b7 %d iters" % (P["richardson_lucy"]["length"], P["richardson_lucy"]["iterations"]),
    "richardson_lucy_adaptive": "L \u2208 {%s} \u00b7 %d iters" % (
        ",".join(str(x) for x in P["richardson_lucy_adaptive"]["lengths"]),
        P["richardson_lucy_adaptive"]["iterations"]),
    "combo_clahe_unsharp": "CLAHE \u2192 unsharp \u03c3 %.1f \u00b7 %.1f" % (
        P["combo_clahe_unsharp"]["sigma"], P["combo_clahe_unsharp"]["amount"]),
    "combo_wiener_clahe": "Wiener L=%d \u2192 CLAHE clip %.1f" % (
        P["combo_wiener_clahe"]["length"], P["combo_wiener_clahe"]["clip_limit"]),
    "combo_wiener_median": "Wiener L=%d \u2192 median %d\u00d7%d" % (
        P["combo_wiener_median"]["length"], P["combo_wiener_median"]["size"], P["combo_wiener_median"]["size"]),
}

GROUP = {
    "hist_eq": "tone",
    "gamma": "tone",
    "clahe": "tone",
    "retinex": "tone",
    "unsharp": "sharpen",
    "gaussian": "smooth",
    "median": "smooth",
    "wiener": "deconvolve",
    "wiener_adaptive": "deconvolve",
    "richardson_lucy": "deconvolve",
    "richardson_lucy_adaptive": "deconvolve",
    "combo_clahe_unsharp": "combined",
    "combo_wiener_clahe": "combined",
    "combo_wiener_median": "combined",
}

METHOD_ORDER = ["clahe", "wiener", "unsharp", "richardson_lucy", "hist_eq",
                "gamma", "gaussian", "median", "retinex", "wiener_adaptive",
                "richardson_lucy_adaptive", "combo_clahe_unsharp",
                "combo_wiener_clahe", "combo_wiener_median"]

SHORT = {
    "clahe": "CLAHE",
    "wiener": "Wiener",
    "unsharp": "Unsharp",
    "richardson_lucy": "Richardson-Lucy",
    "hist_eq": "Histogram EQ",
    "gamma": "Gamma",
    "gaussian": "Gaussian",
    "median": "Median",
    "retinex": "Retinex",
    "wiener_adaptive": "Wiener adaptive",
    "richardson_lucy_adaptive": "RL adaptive",
    "combo_clahe_unsharp": "CLAHE+Unsharp",
    "combo_wiener_clahe": "Wiener+CLAHE",
    "combo_wiener_median": "Wiener+Median",
}

SUMMARY = {}
with open(os.path.join(PIPE, "summary.csv")) as fh:
    head = fh.readline().strip().split(",")
    for line in fh:
        row = dict(zip(head, line.strip().split(",")))
        SUMMARY[row["method"]] = row

LABEL_TO_KEY = {label: key for key, (label, _fn) in REGISTRY.items()}

# Protocol, from results/split.json in the project repository: 1,100 pairs drawn
# with seed 2026 from the 10,408 in the release, 500 for tuning and 600 held out
# for the test split. The test size is also read from summary.csv itself, where
# every operator row carries its own n.
PROTOCOL = {"drawn": 1100, "tuning": 500, "test": 600, "seed": 2026,
            "release_pairs": 10408, "lowlight_threshold": 60.0}


# ---------------------------------------------------------------------------
# images
# ---------------------------------------------------------------------------
def to_b64(arr):
    a = np.clip(np.rint(np.asarray(arr, dtype=np.float64)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_gray(path):
    """BT.601 luminance, exactly as data.to_gray does."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114


def resolve_pair(pair_id):
    """Return (blur, sharp_or_None, meta) for a pair id."""
    if pair_id.startswith("demo:"):
        key = pair_id.split(":", 1)[1]
        d = DEMO_BY_KEY[key]
        blur = load_gray(os.path.join(DEMO, key + "_blur.png"))
        sharp = load_gray(os.path.join(DEMO, key + "_sharp.png"))
        return blur, sharp, {"name": d["name"], "condition": d["condition"],
                             "source": "bundled demo pair (cropped from the project's own figure)"}
    if pair_id.startswith("dataset:"):
        name = pair_id.split(":", 1)[1]
        root = DATASET_ROOT
        blur = load_gray(os.path.join(root, "blur", name))
        sp = os.path.join(root, "sharp", name)
        sharp = load_gray(sp) if os.path.exists(sp) else None
        return blur, sharp, {"name": name, "condition": "",
                             "source": "LPBlur dataset at " + root}
    if pair_id.startswith("upload:"):
        with SESSION_LOCK:
            up = dict(SESSION["upload"])
        if "blur" not in up:
            raise ValueError("no uploaded plate yet")
        blur = load_gray(up["blur"])
        sharp = load_gray(up["sharp"]) if "sharp" in up else None
        return blur, sharp, {"name": up.get("name", "uploaded plate"),
                             "condition": "uploaded", "source": "your own file"}
    raise ValueError("unknown pair " + pair_id)


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------
def frames_for(key, img):
    """Genuine intermediates of the real chain, built only from pipeline functions."""
    out = []
    p = PARAMS
    if key == "richardson_lucy":
        psf = methods.motion_psf(p["richardson_lucy"]["length"], p["richardson_lucy"]["angle"])
        for it in (1, 5, 15):
            out.append(("iteration %d" % it,
                        methods.richardson_lucy(img, psf, it),
                        "%d of %d Richardson-Lucy iterations" % (it, p["richardson_lucy"]["iterations"])))
    elif key == "richardson_lucy_adaptive":
        for L in (3, 7, 13):
            out.append(("PSF L=%d" % L,
                        methods.richardson_lucy(img, methods.motion_psf(L, p["richardson_lucy_adaptive"]["angle"]),
                                                p["richardson_lucy_adaptive"]["iterations"]),
                        "candidate blur length %d" % L))
    elif key == "wiener_adaptive":
        for L in (3, 7, 13):
            out.append(("PSF L=%d" % L,
                        methods.wiener_deconv(img, methods.motion_psf(L, p["wiener_adaptive"]["angle"]),
                                              K=p["wiener_adaptive"]["K"]),
                        "candidate blur length %d" % L))
    elif key == "unsharp":
        low = methods.gaussian_smooth(img, p["unsharp"]["sigma"])
        out.append(("low-pass", low, "Gaussian \u03c3 = %.1f" % p["unsharp"]["sigma"]))
        out.append(("high-pass", np.clip(img - low + 128.0, 0, 255),
                    "input minus low-pass, biased to mid-grey"))
    elif key == "retinex":
        out.append(("illumination", methods.gaussian_smooth(img, p["retinex"]["sigma"]),
                    "illumination estimate G_\u03c3*I, \u03c3 = %.0f" % p["retinex"]["sigma"]))
    elif key == "combo_clahe_unsharp":
        out.append(("CLAHE", methods.clahe(img, p["combo_clahe_unsharp"]["clip_limit"],
                                          tuple(p["combo_clahe_unsharp"]["grid"])),
                    "stage 1 of 2"))
    elif key == "combo_wiener_clahe":
        out.append(("Wiener", methods.wiener_deconv(
            img, methods.motion_psf(p["combo_wiener_clahe"]["length"], p["combo_wiener_clahe"]["angle"]),
            K=p["combo_wiener_clahe"]["K"]), "stage 1 of 2"))
    elif key == "combo_wiener_median":
        out.append(("Wiener", methods.wiener_deconv(
            img, methods.motion_psf(p["combo_wiener_median"]["length"], p["combo_wiener_median"]["angle"]),
            K=p["combo_wiener_median"]["K"]), "stage 1 of 2"))
    return out


def histogram64(img):
    """64-bin intensity histogram, normalised to its own maximum."""
    h = np.bincount(np.clip(np.rint(img), 0, 255).astype(np.uint8).ravel(),
                    minlength=256).astype(np.float64)
    h = h.reshape(64, 4).sum(axis=1)
    m = h.max() or 1.0
    return [round(float(v / m), 4) for v in h]


def curve_for(key, img):
    """Small 1-D plot data: the transfer curve or the histogram it works on."""
    if key == "hist_eq":
        x = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        hist = np.bincount(x.ravel(), minlength=256).astype(np.float64)
        cdf = np.cumsum(hist)
        nz = np.nonzero(hist)[0]
        cdf_min = cdf[nz[0]] if nz.size else 0.0
        denom = max(cdf[-1] - cdf_min, 1e-9)
        lut = np.rint((cdf - cdf_min) / denom * 255.0)
        return {"type": "curve", "x": list(range(0, 256, 4)),
                "y": [float(lut[i]) for i in range(0, 256, 4)],
                "caption": "CDF \u2192 8-bit mapping"}
    if key == "gamma":
        g = PARAMS["gamma"]["gamma"]
        xs = list(range(0, 256, 4))
        return {"type": "curve", "x": xs,
                "y": [float(255.0 * (i / 255.0) ** g) for i in xs],
                "caption": "tone curve \u03b3 = %.2f" % g}
    return None


def run_one(pair_id, key):
    blur, sharp, meta = resolve_pair(pair_id)
    label, fn = REGISTRY[key]
    t0 = time.perf_counter()
    result = fn(blur)
    dt = (time.perf_counter() - t0) * 1000.0

    frames = [{"label": "input", "img": to_b64(blur), "note": "blurred input"}]
    frames += [{"label": lab, "img": to_b64(arr), "note": note} for lab, arr, note in frames_for(key, blur)]
    frames.append({"label": "result", "img": to_b64(result), "note": label})
    delta = np.clip(128.0 + 3.0 * (result - blur), 0, 255)
    frames.append({"label": "\u0394 \u00d73", "img": to_b64(delta),
                   "note": "what the operator added: result minus input, \u00d73, mid-grey = no change"})

    hist = {
        "input": histogram64(blur),
        "result": histogram64(result),
    }

    payload = {
        "key": key,
        "hist": hist,
        "label": label,
        "params": PARAM_TEXT.get(key, ""),
        "group": GROUP.get(key, ""),
        "runtime_ms": round(dt, 2),
        "frames": frames,
        "curve": curve_for(key, blur),
        "before": to_b64(blur),
        "after": to_b64(result),
        "meta": meta,
    }
    if sharp is not None:
        payload["metrics"] = metrics.all_metrics(result, sharp)
        payload["input_metrics"] = metrics.all_metrics(blur, sharp)
    else:
        payload["metrics"] = {"grad": metrics.gradient_magnitude(result),
                              "lapvar": metrics.laplacian_variance(result)}
        payload["input_metrics"] = {"grad": metrics.gradient_magnitude(blur),
                                    "lapvar": metrics.laplacian_variance(blur)}
        payload["no_reference"] = True
    if sharp is not None:
        payload["reference"] = to_b64(sharp)
    return payload


def run_all(pair_id):
    blur, sharp, meta = resolve_pair(pair_id)
    rows = []
    for key in METHOD_ORDER:
        label, fn = REGISTRY[key]
        t0 = time.perf_counter()
        out = fn(blur)
        dt = (time.perf_counter() - t0) * 1000.0
        row = {"key": key, "label": label, "params": PARAM_TEXT.get(key, ""),
               "group": GROUP.get(key, ""), "runtime_ms": round(dt, 2),
               "thumb": to_b64(out)}
        if sharp is not None:
            m = metrics.all_metrics(out, sharp)
            row.update({"psnr": m["psnr"], "ssim": m["ssim"], "mse": m["mse"],
                        "mae": m["mae"], "grad": m["grad"]})
        else:
            row.update({"grad": metrics.gradient_magnitude(out)})
        rows.append(row)
    payload = {"pair": meta, "rows": rows, "has_reference": sharp is not None}
    if sharp is not None:
        base = metrics.all_metrics(blur, sharp)
        payload["input"] = {"psnr": base["psnr"], "ssim": base["ssim"],
                            "mse": base["mse"], "mae": base["mae"], "grad": base["grad"]}
        payload["reference_thumb"] = to_b64(sharp)
    payload["input_thumb"] = to_b64(blur)
    return payload


def dataset_pairs(limit=60):
    blur_dir = os.path.join(DATASET_ROOT, "blur")
    if not os.path.isdir(blur_dir):
        return []
    names = sorted(f for f in os.listdir(blur_dir) if f.lower().endswith(".jpg"))
    return names[:limit]


def num(row, field):
    """Float from a summary.csv cell, or None when the method has no row."""
    if not row:
        return None
    value = row.get(field)
    if value in (None, ""):
        return None
    return float(value)


def meta():
    methods_out = []
    test_n = None
    for key in METHOD_ORDER:
        label, _fn = REGISTRY[key]
        row = SUMMARY.get(label)
        if row:
            test_n = int(row["n"])
        methods_out.append({
            "key": key,
            "label": label,
            "short": SHORT.get(key, label),
            "params": PARAM_TEXT.get(key, ""),
            "group": GROUP.get(key, ""),
            # evaluated is False for an operator the project implements but has
            # no test-split row for (Richardson-Lucy with the adaptive PSF).
            "evaluated": bool(row),
            "test_n": int(row["n"]) if row else None,
            "test_psnr": num(row, "psnr_mean"),
            "test_psnr_std": num(row, "psnr_std"),
            "test_ssim": num(row, "ssim_mean"),
            "test_ssim_std": num(row, "ssim_std"),
            "test_mse": num(row, "mse_mean"),
            "test_dpsnr": num(row, "psnr_delta"),
            "test_grad": num(row, "grad_mean"),
            "test_wins": int(row["wins_psnr"]) if row else None,
            "test_ms": num(row, "runtime_ms"),
        })
    # The baseline row in the committed summary.csv carries n = 1200: an
    # evaluate.py --merge run appended a second copy of the 600 baseline rows to
    # per_image_metrics.csv. Duplicated rows leave the means untouched, but the
    # test size is taken from the operator rows, never from that row.
    test_n = test_n or PROTOCOL["test"]
    base = SUMMARY.get("blur (input)", {})
    return {
        "pairs": [{"id": "demo:" + d["key"], "name": d["name"],
                   "condition": d["condition"], "source": "demo"} for d in DEMO_INDEX],
        "dataset": {"root": DATASET_ROOT, "available": bool(dataset_pairs(1)),
                    "pairs": dataset_pairs()},
        "methods": methods_out,
        "protocol": dict(PROTOCOL, test=test_n),
        "params": PARAMS,
        "baseline": {
            "psnr": num(base, "psnr_mean"), "ssim": num(base, "ssim_mean"),
            "mse": num(base, "mse_mean"), "grad": num(base, "grad_mean"),
            "n": test_n,
        },
        "project": {
            "repo": "github.com/nourhantaha2006/lpblur-plate-enhancement",
            "dataset": "LPBlur \u00b7 Gong et al., IJCAI 2024",
            "title": "Grayscale license-plate enhancement",
        },
    }


# ---------------------------------------------------------------------------
# http
# ---------------------------------------------------------------------------
SESSION = {"upload": {}}
SESSION_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "LPBlurStudio/1.0"

    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path in ("/", "/index.html"):
                return self._file(os.path.join(UI, "index.html"), "text/html; charset=utf-8")
            if u.path.startswith("/ui/"):
                return self._file(os.path.join(UI, os.path.basename(u.path)),
                                  {"css": "text/css; charset=utf-8",
                                   "js": "application/javascript; charset=utf-8"}.get(
                                      u.path.rsplit(".", 1)[-1], "application/octet-stream"))
            if u.path.startswith("/demo/"):
                return self._file(os.path.join(DEMO, os.path.basename(u.path)), "image/png")
            if u.path == "/api/meta":
                return self._json(meta())
            if u.path == "/api/run":
                pair = q.get("pair", ["demo:ex02"])[0]
                key = q.get("method", ["clahe"])[0]
                return self._json(run_one(pair, key))
            if u.path == "/api/runall":
                pair = q.get("pair", ["demo:ex02"])[0]
                return self._json(run_all(pair))
            return self._send(404, "not found", "text/plain")
        except Exception as exc:  # surface the real error to the UI
            return self._json({"error": "%s: %s" % (type(exc).__name__, exc)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/upload":
                role = q.get("role", ["blur"])[0]
                name = q.get("name", ["uploaded plate"])[0]
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                if not raw:
                    return self._json({"error": "empty upload"}, 400)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                p = os.path.join("/tmp", "lpblur_upload_%s.png" % role)
                img.save(p)
                with SESSION_LOCK:
                    SESSION["upload"][role] = p
                    SESSION["upload"]["name"] = name
                return self._json({"ok": True, "role": role, "size": list(img.size)})
            if u.path == "/api/reset":
                with SESSION_LOCK:
                    SESSION["upload"] = {}
                return self._json({"ok": True})
            return self._send(404, "not found", "text/plain")
        except Exception as exc:
            return self._json({"error": "%s: %s" % (type(exc).__name__, exc)}, 500)

    def _file(self, path, ctype):
        if not os.path.isfile(path):
            return self._send(404, "not found", "text/plain")
        with open(path, "rb") as fh:
            data = fh.read()
        self._send(200, data, ctype)


def open_browser(url):
    for cmd in (["wslview", url], ["xdg-open", url], ["cmd.exe", "/c", "start", "", url]):
        try:
            import subprocess
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except Exception:
            continue
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main():
    port = int(os.environ.get("LPBLUR_PORT", "8770"))
    # Address the server listens on. Loopback by default, so nothing off the
    # machine can reach it. Set LPBLUR_HOST=0.0.0.0 to accept connections from
    # outside the machine, which is what a hosted notebook's port proxy needs.
    host = os.environ.get("LPBLUR_HOST", "127.0.0.1")
    httpd = None
    for p in range(port, port + 20):
        try:
            httpd = ThreadingHTTPServer((host, p), Handler)
            port = p
            break
        except OSError:
            continue
    if httpd is None:
        print("Could not find a free port near %d" % port)
        return
    url = "http://127.0.0.1:%d/" % port
    print("")
    print("  LPBlur Studio is running")
    print("  --------------------------------------------")
    print("  Open:  %s" % url)
    print("  Stop:  Ctrl+C")
    print("")
    if not os.environ.get("LPBLUR_NO_BROWSER"):
        threading.Timer(0.6, open_browser, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")


if __name__ == "__main__":
    main()
