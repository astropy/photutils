# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Private tools for rendering source models that are not integrated over
the pixels.

A source is either integrated over the pixels, or convolved with a PSF
model that already includes the integration over the pixels. Both use
samples of the source on a grid that is finer than the pixels. The
samples are replaced by accurate integrals near the source center, where
the profile of a galaxy can have a sharp peak.
"""

import astropy.units as u
import numpy as np

__all__ = []

# The half-width in pixels of the region around the source center where
# the source is integrated accurately
CORE_HALF_WIDTH = 1.5

# The number of times that the size of the integration intervals is
# halved toward the source center. The smallest interval is about 0.0004
# pixels.
N_HALVINGS = 12

# The Gauss-Legendre nodes and weights for an interval from 0 to 1
NODES = 0.5 * (np.polynomial.legendre.leggauss(4)[0] + 1)
WEIGHTS = 0.5 * np.polynomial.legendre.leggauss(4)[1]


def evaluate_model(model, x, y):
    """
    Evaluate a model on coordinate arrays of any number of dimensions.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The model to evaluate.

    x, y : `~numpy.ndarray`
        The coordinates, which are broadcast against each other.

    Returns
    -------
    values : `~numpy.ndarray`
        The model values, without units.
    """
    x, y = np.broadcast_arrays(x, y)
    values = model(x.ravel(), y.ravel())
    if isinstance(values, u.Quantity):
        values = values.value
    return np.reshape(values, x.shape)


def get_nodes(edges, center):
    """
    Return the nodes and weights that integrate over adjacent intervals
    along one axis.

    The intervals are divided into pieces that are smaller toward the
    source center, so that the integrals are accurate for a sharp peak
    of any size.

    Parameters
    ----------
    edges : 1D `~numpy.ndarray`
        The edges of the intervals in increasing order.

    center : float
        The source center.

    Returns
    -------
    nodes, weights : 1D `~numpy.ndarray`
        The nodes and weights of all the intervals.

    starts : 1D `~numpy.ndarray`
        The index of the first node of each interval.
    """
    steps = CORE_HALF_WIDTH * 0.5**np.arange(N_HALVINGS + 1)
    breaks = np.concatenate((edges, center - steps, [center], center + steps))
    breaks = np.unique(breaks[(breaks >= edges[0]) & (breaks <= edges[-1])])
    widths = np.diff(breaks)[:, None]
    nodes = (breaks[:-1, None] + widths * NODES).ravel()
    weights = (widths * WEIGHTS).ravel()
    return nodes, weights, np.searchsorted(nodes, edges[:-1])


def integrate_boxes(model, xedges, yedges, xypos):
    """
    Integrate a source over a grid of adjacent boxes.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The source model.

    xedges, yedges : 1D `~numpy.ndarray`
        The edges of the columns and rows of boxes in increasing order.

    xypos : 2-tuple of float
        The (x, y) position of the source.

    Returns
    -------
    flux : 2D `~numpy.ndarray`
        The flux of the source in each box.
    """
    x_nodes, x_weights, x_starts = get_nodes(xedges, xypos[0])
    y_nodes, y_weights, y_starts = get_nodes(yedges, xypos[1])
    values = evaluate_model(model, x_nodes, y_nodes[:, None])
    values *= x_weights * y_weights[:, None]
    flux = np.add.reduceat(values, y_starts, axis=0)
    return np.add.reduceat(flux, x_starts, axis=1)


def integrate_pixels(model, slices, xypos, oversample):
    """
    Integrate a source over the pixels.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The source model.

    slices : tuple of 2 slice
        The (y, x) slices of the pixels to render.

    xypos : 2-tuple of float
        The (x, y) position of the source.

    oversample : int
        The number of samples along each axis of each pixel.

    Returns
    -------
    cutout : 2D `~numpy.ndarray`
        The flux of the source in each pixel.
    """
    ypix, xpix = (np.arange(slc.start, slc.stop, dtype=float)
                  for slc in slices)
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    cutout = np.zeros((len(ypix), len(xpix)))
    xsub = (xpix[:, None] + offsets).ravel()
    for offset in offsets:
        # One row of samples at a time limits the memory use
        values = evaluate_model(model, xsub, (ypix + offset)[:, None])
        cutout += values.reshape(*cutout.shape, oversample).sum(axis=2)
    cutout /= oversample**2

    # Replace the pixels near the source center
    xcore, ycore = (np.abs(pix - np.floor(pos + 0.5)) < CORE_HALF_WIDTH
                    for pix, pos in zip((xpix, ypix), xypos, strict=True))
    if np.any(xcore) and np.any(ycore):
        xedges, yedges = (np.append(pix[core], pix[core][-1] + 1) - 0.5
                          for pix, core in ((xpix, xcore), (ypix, ycore)))
        cutout[np.ix_(ycore, xcore)] = integrate_boxes(model, xedges, yedges,
                                                       xypos)
    return cutout


def sample_source(model, xypos, cells, oversample):
    """
    Return the flux of a source in the cells of a fine grid that is
    centered on the source.

    Parameters
    ----------
    model : 2D `astropy.modeling.Model`
        The source model.

    xypos : 2-tuple of float
        The (x, y) position of the source.

    cells : 2-tuple of 1D `~numpy.ndarray`
        The integer (x, y) positions of the cells relative to the cell
        that is centered on the source.

    oversample : int
        The number of cells per pixel along each axis.

    Returns
    -------
    flux : 2D `~numpy.ndarray`
        The flux of the source in each cell.
    """
    xcells, ycells = cells
    flux = evaluate_model(model, xypos[0] + xcells / oversample,
                          xypos[1] + ycells[:, None] / oversample)
    flux = flux / oversample**2

    # Replace the cells near the source center
    xcore, ycore = (np.abs(arr) <= CORE_HALF_WIDTH * oversample
                    for arr in cells)
    if np.any(xcore) and np.any(ycore):
        xedges, yedges = (
            pos + (np.append(arr[core], arr[core][-1] + 1) - 0.5) / oversample
            for pos, arr, core in zip(xypos, cells, (xcore, ycore),
                                      strict=True))
        flux[np.ix_(ycore, xcore)] = integrate_boxes(model, xedges, yedges,
                                                     xypos)
    return flux


class PSFConvolver:
    """
    Class to render sources convolved with a PSF model.

    Each source is sampled on a fine grid that is centered on it. The
    samples are convolved with the PSF model, which is evaluated at the
    offsets between the pixel centers and the grid. The PSF model
    already includes the integration over the pixels, so the result at
    the pixel centers is the flux in each pixel.

    Parameters
    ----------
    psf_model : 2D `astropy.modeling.Model`
        The PSF model with a flux of 1. Its position parameters are
        changed.

    xy_names : 2-tuple of str
        The names of the (x, y) position parameters of ``psf_model``.

    psf_shape : 2-tuple of int
        The (ny, nx) shape in pixels of the region around its center
        where ``psf_model`` is not zero.

    shape : 2-tuple of int
        The (ny, nx) shape of the image.

    oversample : int
        The number of grid cells per pixel along each axis.
    """

    def __init__(self, psf_model, xy_names, psf_shape, shape, oversample):
        self.psf_model = psf_model
        self.xy_names = xy_names
        # The (x, y) sizes
        self.psf_half_sizes = [int(np.ceil(0.5 * size * oversample))
                               for size in psf_shape[::-1]]
        self.image_sizes = [int(size) for size in shape[::-1]]
        self.oversample = oversample

    def _get_axis_grids(self, pos, model_size, image_size, psf_half_size):
        """
        Get the source cells, the PSF offsets, and the pixels along one
        axis.

        Parameters
        ----------
        pos : float
            The source position.

        model_size : int
            The size of the source in pixels.

        image_size : int
            The size of the image in pixels.

        psf_half_size : int
            The half-size of the PSF in cells.

        Returns
        -------
        cells : 1D `~numpy.ndarray`
            The integer positions of the source cells relative to the
            source.

        offsets : 1D `~numpy.ndarray`
            The positions in pixels where the PSF is evaluated relative
            to the source.

        pixels : `slice`
            The pixels of the image that the convolved source covers.

        indices : `slice`
            The elements of the convolution at the centers of
            ``pixels``.
        """
        oversample = self.oversample
        # The pixel centers are at a constant fraction of a cell from
        # the grid, because there is a whole number of cells per pixel
        fraction = (-pos * oversample) % 1.0
        # The cell position of the center of pixel 0
        first = round(-pos * oversample - fraction)

        half_size = int(0.5 * model_size * oversample)
        # Only the cells whose light can reach the image are needed
        start = max(-half_size, first - psf_half_size - 1)
        stop = min(half_size,
                   first + (image_size - 1) * oversample + psf_half_size + 1)
        cells = np.arange(start, stop + 1)
        psf_cells = np.arange(-psf_half_size - 1, psf_half_size + 1)

        # Element 0 of the convolution is at this cell position
        origin = start + psf_cells[0]
        n_elements = len(cells) + len(psf_cells) - 1
        pixel_start = max(0, -((first - origin) // oversample))
        pixel_stop = min(image_size,
                         (origin + n_elements - 1 - first) // oversample + 1)
        index = first + pixel_start * oversample - origin
        n_pixels = max(pixel_stop - pixel_start, 0)
        return (cells, (psf_cells + fraction) / oversample,
                slice(pixel_start, pixel_start + n_pixels),
                slice(index, index + n_pixels * oversample, oversample))

    def render(self, model, xypos, model_shape):
        """
        Render a source.

        Parameters
        ----------
        model : 2D `astropy.modeling.Model`
            The source model.

        xypos : 2-tuple of float
            The (x, y) position of the source.

        model_shape : 2-tuple of int
            The (ny, nx) shape in pixels of the region around the source
            where ``model`` is evaluated.

        Returns
        -------
        slices : tuple of 2 slice or `None`
            The (y, x) slices of the image that the convolved source
            covers, or `None` if it does not reach the image.

        cutout : 2D `~numpy.ndarray` or `None`
            The flux of the convolved source in each pixel of
            ``slices``.
        """
        # scipy.signal is slow to import, so it is imported only when needed
        from scipy.signal import fftconvolve

        xgrid, ygrid = (self._get_axis_grids(*args) for args in zip(
            xypos, model_shape[::-1], self.image_sizes, self.psf_half_sizes,
            strict=True))
        xcells, xoffsets, xpixels, xindices = xgrid
        ycells, yoffsets, ypixels, yindices = ygrid
        if (len(xcells) == 0 or len(ycells) == 0
                or xpixels.start == xpixels.stop
                or ypixels.start == ypixels.stop):
            return None, None

        flux = sample_source(model, xypos, (xcells, ycells), self.oversample)
        for name, pos in zip(self.xy_names, xypos, strict=True):
            setattr(self.psf_model, name, pos)
        psf = evaluate_model(self.psf_model, xypos[0] + xoffsets,
                             xypos[1] + yoffsets[:, None])

        cutout = fftconvolve(flux, psf)[yindices, xindices]
        if np.min(flux) >= 0 and np.min(psf) >= 0:
            # Remove negative rounding errors
            cutout = np.maximum(cutout, 0)
        return (ypixels, xpixels), cutout
