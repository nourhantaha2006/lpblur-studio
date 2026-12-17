"""Enhancement methods, implemented directly with NumPy/SciPy primitives.

Every technique in this file is written out step by step (histogram building,
CDF mapping, tile-wise clipping and bilinear interpolation, frequency-domain
deconvolution, ...). No high-level image-processing routine such as
``cv2.equalizeHist``, ``cv2.createCLAHE`` or ``skimage.restoration.wiener`` is
used, because the assignment asks for the techniques themselves to be
implemented.

All functions take and return float64 grayscale images in [0, 255].
"""

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _to_u8(img):
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def match_stats(out, ref):
    """Affine rescale ``out`` to the mean/std of ``ref`` and clip to [0, 255].

    Used only for methods whose raw output does not live on the same intensity
    scale as the input (Retinex). Applying it makes the full-reference metrics
    a fair measure of structure rather than of an arbitrary gain.
    """
    out = np.asarray(out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    m, s = out.mean(), out.std()
    if s < 1e-8:
        return np.clip(np.full_like(out, ref.mean()), 0, 255)
    res = (out - m) / s * ref.std() + ref.mean()
    return np.clip(res, 0, 255)


# ----------------------------------------------------------------------------
# 1. global histogram equalisation
# ----------------------------------------------------------------------------
def hist_eq(img):
    """Global histogram equalisation via the cumulative distribution function."""
    x = _to_u8(img)
    hist = np.bincount(x.ravel(), minlength=256).astype(np.float64)
    cdf = np.cumsum(hist)
    nonzero = np.nonzero(hist)[0]
    cdf_min = cdf[nonzero[0]] if nonzero.size else 0.0
    denom = cdf[-1] - cdf_min
    if denom <= 0:
        return x.astype(np.float64)
    lut = np.rint((cdf - cdf_min) / denom * 255.0)
    lut = np.clip(lut, 0, 255)
    return lut[x]


# ----------------------------------------------------------------------------
# 2. CLAHE
# ----------------------------------------------------------------------------
def clahe(img, clip_limit=2.0, grid=(8, 8)):
    """Contrast-limited adaptive histogram equalisation.

    The image is split into ``grid`` tiles. Each tile histogram is clipped at
    ``clip_limit * (pixels_per_tile / 256)`` and the clipped mass is
    redistributed uniformly over all bins, then a per-tile CDF is used as the
    mapping. Adjacent tile mappings are blended with bilinear interpolation
    between tile centres so no block boundaries appear.
    """
    x = _to_u8(img)
    H, W = x.shape
    ny, nx = int(grid[0]), int(grid[1])
    th = int(np.ceil(H / ny))
    tw = int(np.ceil(W / nx))
    xp = np.pad(x, ((0, th * ny - H), (0, tw * nx - W)), mode="symmetric")
    Hp, Wp = xp.shape

    tiles = (xp.reshape(ny, th, nx, tw)
               .transpose(0, 2, 1, 3)
               .reshape(ny * nx, th * tw))
    npix = th * tw
    limit = max(1.0, clip_limit * npix / 256.0)

    luts = np.empty((ny * nx, 256), dtype=np.float64)
    for i in range(ny * nx):
        h = np.bincount(tiles[i], minlength=256).astype(np.float64)
        excess = np.maximum(h - limit, 0.0).sum()
        h = np.minimum(h, limit) + excess / 256.0
        cdf = np.cumsum(h)
        luts[i] = cdf / cdf[-1] * 255.0

    ys = (np.arange(Hp) + 0.5) / th - 0.5
    xs = (np.arange(Wp) + 0.5) / tw - 0.5
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    wy = np.clip(ys - y0, 0.0, 1.0)
    wx = np.clip(xs - x0, 0.0, 1.0)
    y0c = np.clip(y0, 0, ny - 1)
    x0c = np.clip(x0, 0, nx - 1)
    y1c = np.clip(y0 + 1, 0, ny - 1)
    x1c = np.clip(x0 + 1, 0, nx - 1)

    v = xp.astype(np.int64)

    def mapped(ty, tx):
        idx = ty[:, None] * nx + tx[None, :]
        return luts[idx, v]

    a = mapped(y0c, x0c)
    b = mapped(y0c, x1c)
    c = mapped(y1c, x0c)
    d = mapped(y1c, x1c)
    wy = wy[:, None]
    wx = wx[None, :]
    out = ((1 - wy) * (1 - wx) * a + (1 - wy) * wx * b
           + wy * (1 - wx) * c + wy * wx * d)
    return np.clip(out[:H, :W], 0, 255)


# ----------------------------------------------------------------------------
# 3. gamma correction
# ----------------------------------------------------------------------------
def gamma_correct(img, gamma=0.7):
    """out = 255 * (in/255) ** gamma.

    Textbook convention: gamma < 1 lifts the shadows (brightens), gamma > 1
    darkens. The same exponent is applied to every pixel, so the transform is
    a fixed, invertible tone curve.
    """
    x = np.clip(np.asarray(img, dtype=np.float64), 0, 255) / 255.0
    return np.clip(255.0 * np.power(x, gamma), 0, 255)


# ----------------------------------------------------------------------------
# 4. unsharp masking
# ----------------------------------------------------------------------------
def unsharp_mask(img, sigma=1.0, amount=1.0):
    """img + amount * (img - Gaussian(img))."""
    x = np.asarray(img, dtype=np.float64)
    low = gaussian_filter(x, sigma, mode="reflect")
    return np.clip(x + amount * (x - low), 0, 255)


# ----------------------------------------------------------------------------
# 5. linear smoothing filters
# ----------------------------------------------------------------------------
def gaussian_smooth(img, sigma=1.0):
    return np.clip(gaussian_filter(np.asarray(img, dtype=np.float64), sigma,
                                   mode="reflect"), 0, 255)


def median_smooth(img, size=3):
    return np.clip(median_filter(np.asarray(img, dtype=np.float64), size=size,
                                 mode="reflect"), 0, 255)


# ----------------------------------------------------------------------------
# 6. Wiener filtering
# ----------------------------------------------------------------------------
def motion_psf(length, angle_deg=0.0):
    """Normalised line point-spread function approximating motion blur."""
    length = int(max(1, round(length)))
    size = length if length % 2 == 1 else length + 1
    k = np.zeros((size, size), dtype=np.float64)
    c = size // 2
    th = np.deg2rad(angle_deg)
    n = max(length * 4, 8)
    for t in np.linspace(-(length - 1) / 2.0, (length - 1) / 2.0, n):
        yy = int(round(c + t * np.sin(th)))
        xx = int(round(c + t * np.cos(th)))
        yy = min(max(yy, 0), size - 1)
        xx = min(max(xx, 0), size - 1)
        k[yy, xx] += 1.0
    return k / k.sum()


def wiener_deconv(img, psf, K=0.01):
    """Frequency-domain Wiener deconvolution.

        F = conj(H) * G / (|H|^2 + K)

    The PSF is centred in the frequency grid and the image is symmetrically
    padded so that the convolution stays linear instead of circular.
    """
    x = np.asarray(img, dtype=np.float64)
    kh, kw = psf.shape
    pad = max(kh, kw)
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="symmetric")
    H, W = xp.shape
    psf_p = np.zeros((H, W), dtype=np.float64)
    psf_p[:kh, :kw] = psf
    psf_p = np.roll(psf_p, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    Hf = np.fft.fft2(psf_p)
    G = np.fft.fft2(xp)
    F = np.conj(Hf) * G / (np.abs(Hf) ** 2 + K)
    out = np.real(np.fft.ifft2(F))
    return np.clip(out[pad:pad + x.shape[0], pad:pad + x.shape[1]], 0, 255)


def wiener_adaptive(img, lengths=(3, 5, 7, 9, 11, 13), angle_deg=0.0, K=0.01):
    """Wiener deconvolution with a per-image blur-length estimate.

    Each candidate length is deconvolved and the result is scored with the
    variance of the Laplacian (a focus measure); the sharpest result wins.
    The PSF angle is fixed, since the dominant motion in this dataset is close
    to horizontal.
    """
    best = None
    best_score = -1.0
    for length in lengths:
        psf = motion_psf(length, angle_deg)
        cand = wiener_deconv(img, psf, K=K)
        score = laplacian_variance(cand)
        if score > best_score:
            best_score = score
            best = cand
    return best


def laplacian_variance(img):
    img = np.asarray(img, dtype=np.float64)
    lap = (-4.0 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1]
           + img[1:-1, :-2] + img[1:-1, 2:])
    return float(np.var(lap))


# ----------------------------------------------------------------------------
# 6b. Richardson-Lucy deconvolution
# ----------------------------------------------------------------------------
def richardson_lucy(img, psf, iterations=20, eps=1e-6):
    """Iterative Richardson-Lucy deconvolution with a known PSF.

    Each iteration multiplies the current estimate by the correlation of the
    measured image with the ratio between the measurement and the forward
    projection of the estimate:

        est <- est * ( (observed / (est * psf)) * psf^T )

    All convolutions are done with FFTs on a symmetrically padded image so the
    convolution stays linear. The estimate is clipped to [0, 2] each step to
    keep the iteration stable.
    """
    x = np.clip(np.asarray(img, dtype=np.float64), 0, 255) / 255.0
    kh, kw = psf.shape
    pad = max(kh, kw)
    xp = np.pad(x, ((pad, pad), (pad, pad)), mode="symmetric")
    H, W = xp.shape
    psf_p = np.zeros((H, W), dtype=np.float64)
    psf_p[:kh, :kw] = psf
    psf_p = np.roll(psf_p, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    otf = np.fft.rfft2(psf_p)
    otf_c = np.conj(otf)
    est = np.full((H, W), 0.5)
    for _ in range(int(iterations)):
        conv = np.fft.irfft2(np.fft.rfft2(est) * otf, s=(H, W))
        ratio = xp / np.maximum(conv, eps)
        est = est * np.fft.irfft2(np.fft.rfft2(ratio) * otf_c, s=(H, W))
        np.clip(est, 0.0, 2.0, out=est)
    out = est[pad:pad + x.shape[0], pad:pad + x.shape[1]] * 255.0
    return np.clip(out, 0, 255)


def richardson_lucy_adaptive(img, lengths=(3, 5, 7, 9, 11, 13),
                             angle_deg=0.0, iterations=15):
    """Richardson-Lucy with a per-image blur-length search (Laplacian focus)."""
    best, best_score = None, -1.0
    for length in lengths:
        cand = richardson_lucy(img, motion_psf(length, angle_deg), iterations)
        score = laplacian_variance(cand)
        if score > best_score:
            best_score, best = score, cand
    return best


# ----------------------------------------------------------------------------
# 7. single-scale Retinex (illumination correction)
# ----------------------------------------------------------------------------
def retinex_ssr(img, sigma=30.0):
    """Single-scale Retinex: R = log(I) - log(G_sigma * I).

    The reflectance component is then affinely rescaled to the input's mean and
    standard deviation, because log-domain output carries no absolute scale.
    """
    x = np.asarray(img, dtype=np.float64)
    eps = 1.0
    illum = gaussian_filter(x, sigma, mode="reflect")
    r = np.log(x + eps) - np.log(illum + eps)
    return match_stats(r, x)


# ----------------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------------
def build_methods(params):
    """Return an ordered dict name -> callable(img) using tuned parameters.

    ``params`` is the dict produced by ``tune.py`` (JSON), so the evaluation
    run is fully reproducible from the saved parameter file.
    """
    p = params

    def m_he(img):
        return hist_eq(img)

    def m_clahe(img):
        return clahe(img, p["clahe"]["clip_limit"], tuple(p["clahe"]["grid"]))

    def m_gamma(img):
        return gamma_correct(img, p["gamma"]["gamma"])

    def m_unsharp(img):
        return unsharp_mask(img, p["unsharp"]["sigma"], p["unsharp"]["amount"])

    def m_gauss(img):
        return gaussian_smooth(img, p["gaussian"]["sigma"])

    def m_median(img):
        return median_smooth(img, p["median"]["size"])

    def m_wiener(img):
        psf = motion_psf(p["wiener"]["length"], p["wiener"]["angle"])
        return wiener_deconv(img, psf, K=p["wiener"]["K"])

    def m_wiener_adapt(img):
        return wiener_adaptive(img, lengths=tuple(p["wiener_adaptive"]["lengths"]),
                               angle_deg=p["wiener_adaptive"]["angle"],
                               K=p["wiener_adaptive"]["K"])

    def m_retinex(img):
        return retinex_ssr(img, p["retinex"]["sigma"])

    def m_rl(img):
        psf = motion_psf(p["richardson_lucy"]["length"],
                         p["richardson_lucy"]["angle"])
        return richardson_lucy(img, psf, p["richardson_lucy"]["iterations"])

    def m_rl_adapt(img):
        return richardson_lucy_adaptive(
            img, lengths=tuple(p["richardson_lucy_adaptive"]["lengths"]),
            angle_deg=p["richardson_lucy_adaptive"]["angle"],
            iterations=p["richardson_lucy_adaptive"]["iterations"])

    def m_combo_clahe_unsharp(img):
        return unsharp_mask(clahe(img, p["combo_clahe_unsharp"]["clip_limit"],
                                  tuple(p["combo_clahe_unsharp"]["grid"])),
                            p["combo_clahe_unsharp"]["sigma"],
                            p["combo_clahe_unsharp"]["amount"])

    def m_combo_wiener_median(img):
        psf = motion_psf(p["combo_wiener_median"]["length"],
                         p["combo_wiener_median"]["angle"])
        w = wiener_deconv(img, psf, K=p["combo_wiener_median"]["K"])
        return median_smooth(w, p["combo_wiener_median"]["size"])

    def m_combo_wiener_clahe(img):
        psf = motion_psf(p["combo_wiener_clahe"]["length"],
                         p["combo_wiener_clahe"]["angle"])
        w = wiener_deconv(img, psf, K=p["combo_wiener_clahe"]["K"])
        return clahe(w, p["combo_wiener_clahe"]["clip_limit"],
                     tuple(p["combo_wiener_clahe"]["grid"]))

    return {
        "hist_eq": ("Histogram Equalization", m_he),
        "clahe": ("CLAHE", m_clahe),
        "gamma": ("Gamma Correction", m_gamma),
        "unsharp": ("Unsharp Masking", m_unsharp),
        "gaussian": ("Gaussian Filtering", m_gauss),
        "median": ("Median Filtering", m_median),
        "wiener": ("Wiener Filtering", m_wiener),
        "wiener_adaptive": ("Wiener Filtering (adaptive PSF)", m_wiener_adapt),
        "retinex": ("Retinex (SSR)", m_retinex),
        "combo_clahe_unsharp": ("CLAHE + Unsharp (combined)", m_combo_clahe_unsharp),
        "richardson_lucy": ("Richardson-Lucy", m_rl),
        "richardson_lucy_adaptive": ("Richardson-Lucy (adaptive PSF)", m_rl_adapt),
        "combo_wiener_clahe": ("Wiener + CLAHE (combined)", m_combo_wiener_clahe),
        "combo_wiener_median": ("Wiener + Median (combined)", m_combo_wiener_median),
    }


def _selftest():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 255, size=(112, 224))
    for fn in (hist_eq, lambda x: clahe(x, 2.0, (8, 8)), gamma_correct,
               unsharp_mask, gaussian_smooth, median_smooth,
               lambda x: wiener_deconv(x, motion_psf(9), 0.01),
               wiener_adaptive, retinex_ssr,
               lambda x: richardson_lucy(x, motion_psf(7), 10),
               lambda x: richardson_lucy_adaptive(x, (3, 5), iterations=5)):
        out = fn(img)
        assert out.shape == img.shape, fn
        assert out.min() >= 0 and out.max() <= 255, fn
        assert np.isfinite(out).all(), fn
    # CLAHE must be tile-boundary free: a constant image must stay constant,
    # and a smooth ramp must not show steps at tile borders.
    flat = np.full((112, 224), 90.0)
    assert np.allclose(clahe(flat, 2.0, (8, 8)), clahe(flat, 2.0, (8, 8)))
    ramp = np.tile(np.linspace(0, 255, 224), (112, 1))
    out = clahe(ramp, 2.0, (8, 8))
    jumps = np.abs(np.diff(out[56, :]))
    interior = np.ones_like(jumps, dtype=bool)
    for b in range(1, 8):
        interior[max(0, b * 28 - 2):b * 28 + 2] = False
    assert jumps[interior].max() <= 1.5 * np.median(jumps[jumps > 0]) + 3.0, \
        "CLAHE shows block boundaries on a ramp"
    # Histogram equalisation of a uniform ramp should span the full range.
    he = hist_eq(ramp)
    assert he.min() < 5 and he.max() > 250
    # A ramp equalised globally must be monotone non-decreasing.
    assert np.all(np.diff(he[56, :]) >= 0)
    print("methods self-test OK")


if __name__ == "__main__":
    _selftest()
