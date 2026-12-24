"""Atmospheric turbulence noise shared by the heat-haze warp and the GPU light shimmer.

Kept free of torch: ``rendering.heat_haze`` needs it, Studio doesn't.
"""

import numpy as np

# The [heat_haze] settings in pixels (amplitude_px, wind_*_pxs, and the pixels
# of pixel_scale_m) are sizes in a frame this wide. Users scale them to their
# output width, so the shimmer looks the same at any resolution.
HAZE_REFERENCE_WIDTH_PX: int = 1920


def kolmogorov_screen_fft(
    height: int,
    width: int,
    pixel_scale_m: float,
    L0: float,
    seed: int,
) -> np.ndarray:
    """Generate a Kolmogorov-spectrum phase screen via FFT-filtered noise.

    Implements the Von Karman PSD (Kolmogorov with finite outer scale):
        Phi_phi(k) = (k^2 + 1/L0^2)^(-11/6)
    Filters complex white noise in Fourier space by sqrt(Phi_phi(k)) and
    inverse-FFTs to a real-valued phase screen. The screen tiles: opposite
    edges join without a seam.

    The classic Von Karman PSD carries a leading ``0.023 * r0^(-5/3)`` factor
    (r0 = Fried parameter), but the caller renormalizes each screen to a target
    std, so any uniform PSD scale — including that whole factor — cancels
    exactly. Only the PSD *shape* (set by ``L0`` relative to ``pixel_scale_m``)
    survives, so r0 is not a parameter here. Per-layer amplitude is set by the
    layer ``weight`` at renormalization time.

    Args:
        height (int): Screen height in pixels.
        width (int): Screen width in pixels.
        pixel_scale_m (float): Meters per pixel in the atmospheric phase plane.
        L0 (float): Outer scale (m). The largest eddy size; eddy size in the
            output image is approximately L0 / pixel_scale_m pixels.
        seed (int): RNG seed for reproducibility.

    Returns:
        np.ndarray: (H, W) float32 phase screen.
    """
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(height, d=pixel_scale_m)[:, None]
    fx = np.fft.fftfreq(width, d=pixel_scale_m)[None, :]
    k2 = (2 * np.pi * fx) ** 2 + (2 * np.pi * fy) ** 2
    psd = (k2 + (1.0 / L0) ** 2) ** (-11.0 / 6.0)
    psd[0, 0] = 0.0
    noise = rng.standard_normal((height, width)) + 1j * rng.standard_normal((height, width))
    field_F = noise * np.sqrt(psd) * np.sqrt(height * width) * pixel_scale_m
    return np.fft.ifft2(field_F).real.astype(np.float32)
