"""Image coordinates and azimuthally averaged radial profiles."""
import numpy as np


def pixel_radius_arcsec(grid) -> np.ndarray:
    """Radius of every pixel centre from the image centre (pixel npix//2)."""
    x = (np.arange(grid.npix) - grid.npix // 2) * grid.pixel_scale_arcsec
    xx, yy = np.meshgrid(x, x)
    return np.hypot(xx, yy)


def annulus_index(grid, edges_arcsec) -> np.ndarray:
    """Per-pixel annulus index in [0, n_bins); -1 for pixels outside all bins."""
    edges = np.asarray(edges_arcsec, dtype=float)
    idx = np.digitize(pixel_radius_arcsec(grid), edges) - 1
    idx[(idx < 0) | (idx >= edges.size - 1)] = -1
    return idx


def azimuthal_average(image, grid, edges_arcsec, index=None) -> np.ndarray:
    """Mean of ``image`` over each annulus (same annuli for every band)."""
    n_bins = len(edges_arcsec) - 1
    idx = annulus_index(grid, edges_arcsec) if index is None else index
    good = idx >= 0
    counts = np.bincount(idx[good], minlength=n_bins)
    if np.any(counts == 0):
        raise ValueError("an annulus contains no pixels; widen dr or refine the pixel scale")
    sums = np.bincount(idx[good], weights=np.asarray(image)[good], minlength=n_bins)
    return sums / counts
