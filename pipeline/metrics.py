"""Full-reference and no-reference quality metrics, implemented from scratch.

Everything here works on float64 grayscale arrays in the [0, 255] range.

SSIM follows the formulation of Wang et al. (2004): an 11x11 Gaussian window
with sigma = 1.5, C1 = (0.01*L)^2, C2 = (0.03*L)^2, L = 255, and the mean of
the per-pixel similarity map as the image score. No third-party SSIM
implementation is called.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

L = 255.0
SSIM_WINDOW_SIGMA = 1.5
SSIM_TRUNCATE = 3.5  # 11x11 window, as in the original paper
C1 = (0.01 * L) ** 2
C2 = (0.03 * L) ** 2


def mse(a, b):
    """Mean squared error between two same-shaped images."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean((a - b) ** 2))


def mae(a, b):
    """Mean absolute error."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(np.mean(np.abs(a - b)))


def psnr(a, b):
    """Peak signal-to-noise ratio in dB, peak = 255."""
    m = mse(a, b)
    if m <= 0:
        return float("inf")
    return float(10.0 * np.log10(L * L / m))


def ssim(a, b):
    """Mean structural similarity index."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    mu_a = gaussian_filter(a, SSIM_WINDOW_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect")
    mu_b = gaussian_filter(b, SSIM_WINDOW_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect")
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = gaussian_filter(a * a, SSIM_WINDOW_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect") - mu_a2
    sig_b2 = gaussian_filter(b * b, SSIM_WINDOW_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect") - mu_b2
    sig_ab = gaussian_filter(a * b, SSIM_WINDOW_SIGMA, truncate=SSIM_TRUNCATE, mode="reflect") - mu_ab
    num = (2 * mu_ab + C1) * (2 * sig_ab + C2)
    den = (mu_a2 + mu_b2 + C1) * (sig_a2 + sig_b2 + C2)
    smap = num / den
    # Crop the window-radius border, as is standard for SSIM: the Gaussian
    # window is not fully supported there and the edge bias would otherwise
    # dominate on images only 150 px tall.
    b = 5
    if smap.shape[0] > 2 * b and smap.shape[1] > 2 * b:
        smap = smap[b:-b, b:-b]
    return float(np.mean(smap))


def gradient_magnitude(img):
    """Mean gradient magnitude: a no-reference sharpness proxy."""
    gy, gx = np.gradient(np.asarray(img, dtype=np.float64))
    return float(np.mean(np.hypot(gx, gy)))


def laplacian_variance(img):
    """Variance of the 4-neighbour Laplacian: the classic focus measure."""
    img = np.asarray(img, dtype=np.float64)
    lap = (-4.0 * img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1]
           + img[1:-1, :-2] + img[1:-1, 2:])
    return float(np.var(lap))


def all_metrics(estimate, reference):
    """Convenience bundle used by the evaluation scripts."""
    return {
        "mse": mse(estimate, reference),
        "psnr": psnr(estimate, reference),
        "ssim": ssim(estimate, reference),
        "mae": mae(estimate, reference),
        "grad": gradient_magnitude(estimate),
    }


def _selftest():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 255, size=(60, 90))
    assert mse(x, x) == 0.0
    assert psnr(x, x) == float("inf")
    assert abs(ssim(x, x) - 1.0) < 1e-12
    y = np.clip(x + rng.normal(0, 10, size=x.shape), 0, 255)
    assert 0 < ssim(x, y) < 1
    assert psnr(x, y) > 10
    # A constant image should score SSIM ~ 1 against itself and stay finite.
    z = np.full((20, 20), 128.0)
    assert abs(ssim(z, z) - 1.0) < 1e-9
    print("metrics self-test OK: psnr=%.2f ssim=%.4f mae=%.2f"
          % (psnr(x, y), ssim(x, y), mae(x, y)))


if __name__ == "__main__":
    _selftest()
