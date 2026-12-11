# Photutils Benchmarks

This directory contains standalone benchmark scripts for photutils.
They are not part of the installed package or the test suite. Helper
functions shared by the scripts live in `bench_helpers.py`.

Every timing script accepts `--memory`, which also reports the peak and
retained memory of each timed call. The call is made once more under
`tracemalloc` before the timed repeats, so the times are unaffected,
and the memory line is printed just before the timing row it belongs
to. The peak is the largest traced memory above the level at the start
of the call. The retained memory is what remains allocated after the
call returns and unreachable objects are collected, such as values
cached on an object that outlives the call. Only allocations made
through the Python allocator are traced, which includes NumPy arrays
but not memory that extension code obtains from `malloc` directly.

```bash
python benchmarks/bench_segmentation.py --which catalog --memory
```

## Aperture statistics (`bench_aperture_stats.py`)

Benchmarks for `ApertureStats`:

- computing the median and all properties for all of the pixel-based
  aperture types, with and without sigma clipping (the all-properties
  timings exclude the serial per-source cutout and bounding-box
  properties by default; use `--all-properties` to include them)
- the cold cost of each individual property (including its lazy
  dependencies) for a circular aperture, sorted by decreasing
  sigma-clipped time

```bash
python benchmarks/bench_aperture_stats.py
python benchmarks/bench_aperture_stats.py --which threads --n-threads 1,4,12
```

## Aperture photometry (`bench_aperture_photometry.py`)

Benchmarks for `AperturePhotometry`:

- computing the flux (with an error array) for all of the pixel-based
  aperture types and each overlap method (exact, center, and subpixel)
- computing the flux for all of the pixel-based aperture types over a
  set of input configurations: the data only, an error array and a
  mask, float32 data, a segmentation image with the `'mask'` and
  `'correct'` mask methods, and apertures clipped by the image edge

```bash
python benchmarks/bench_aperture_photometry.py
python benchmarks/bench_aperture_photometry.py --n-sources 100000
python benchmarks/bench_aperture_photometry.py --which inputs --repeats 10
```

## SEP comparison (`bench_aperture_sep.py`)

Benchmark and validation of the photutils aperture-photometry entry
points (`aperture_photometry`, `AperturePhotometry`, and
`ApertureStats`) against the SEP package, across masking scenarios
(the `mask` keyword and segmentation-based masking), plus an
`n_threads` sweep of `AperturePhotometry` against the
single-threaded SEP baseline. Requires the optional `sep` package
for the SEP comparisons.

```bash
python benchmarks/bench_aperture_sep.py
python benchmarks/bench_aperture_sep.py --which threads --n-threads 1,4,12
```

## SourceCatalog versus SEP (`bench_catalog_sep.py`)

Benchmark and validation of `SourceCatalog` against the SEP package,
using the same blended Gaussian-pair image, convolved image, and
segmentation image as the `SourceCatalog` benchmarks in
`bench_segmentation.py`. For each `aperture_mask_method` with a SEP
analogue (`'none'` and `'mask'`), the script:

- validates the isophotal properties (centroid and its error,
  covariance, shape parameters, ellipse coefficients, segment flux
  and area, peak, and bounding box) against `sep.extract` run on the
  existing segmentation map, and `kron_radius`, `kron_flux`,
  `flux_radius`, `centroid_win`, and `circular_photometry` against
  the corresponding SEP functions (the module docstring lists the
  conventions that make the two packages comparable)
- benchmarks each of these measurements as a single step (on a
  catalog whose prerequisite properties are already computed) against
  the SEP function with its inputs precomputed, plus the full chain of
  measurements from a cold catalog, reporting the photutils/SEP
  runtime ratio

The script also compares the two packages on a small scene of
unresolved and thin sources (`--which degenerate`), which the Gaussian
scene does not contain. The centroids, the floored minor axis, and
every property of the nonsingular sources are checked strictly. The
shape properties and centroid errors of singular sources differ by
design, because `SourceCatalog` floors each covariance eigenvalue at
`1/12` while SEP adds `1/12` to both variances, so they are only
printed side by side.

Requires the optional `sep` package.

```bash
python benchmarks/bench_catalog_sep.py
python benchmarks/bench_catalog_sep.py --which benchmark --n-sources 4000
python benchmarks/bench_catalog_sep.py --which degenerate
```

## SourceCatalog cross-version validation (`validate_catalog_versions.py`)

Validation of `SourceCatalog` results across photutils versions. The
`dump` command computes every array-valued property (plus the
`flux_radius`, `circular_photometry`, `kron_photometry`, and default
`to_table` outputs) for the benchmark scene and an edge-case scene
across several catalog configurations, using whichever photutils is
importable, and writes them to a file; the `compare` command reports
every entry that differs between two such files, grouped by property,
and the properties that exist in only one version. The `dump` command
uses only APIs available in photutils 3.0.0, so run it once per
installation (e.g., with `PYTHONPATH` pointing at an unpacked wheel,
from a directory without a photutils checkout) and then compare.

```bash
python benchmarks/validate_catalog_versions.py dump old.pkl
python benchmarks/validate_catalog_versions.py dump new.pkl
python benchmarks/validate_catalog_versions.py compare old.pkl new.pkl
```

## Centroids (`bench_centroids.py`)

Benchmarks for the `photutils.centroids` subpackage:

- the per-call cost of the single-source centroid functions
  (`centroid_com`, `centroid_quadratic`, `centroid_1dg`, and
  `centroid_2dg`), with and without an error array
- `centroid_sources` at many positions for each centroid function.

```bash
python benchmarks/bench_centroids.py
python benchmarks/bench_centroids.py --which sources \
    --n-sources 5000 --n-threads 1,4,8
```

## Geometry (`bench_geometry.py`)

Benchmarks for the `photutils.geometry` subpackage:

- the per-call cost of the overlap grid functions
  (`circular_overlap_grid`, `elliptical_overlap_grid`,
  `rectangular_overlap_grid`, and `polygon_overlap_grid`) for each
  overlap method (exact, center, and subpixel)
- the scaling of the exact mode with grid size
- the scaling of `polygon_overlap_grid` with the number of vertices,
  for convex and nonconvex (star-shaped) polygons

```bash
python benchmarks/bench_geometry.py
python benchmarks/bench_geometry.py --which polygon --n-vertices 8,64,512
```

## Isophote (`bench_isophote.py`)

Benchmarks for the `photutils.isophote` subpackage, using a simulated
galaxy image:

- full isophote fitting with `Ellipse.fit_image` for each integration
  mode on a nearly noiseless image (a mode whose fit raises an error is
  reported as failed)
- full fits that continue to the edge of the galaxy, starting from an
  initial ellipse whose shape differs from the galaxy's: on a noisy
  image for each integration mode, on a contaminated image with no
  rejection, a mask, sigma clipping, or both, and on a large (2048x2048)
  noisy image (each fit also reports its total number of iterations)
- forced measurements with `Ellipse.measure_isophotes`, applying the
  isophotes fit on one noisy image to a second image of the same galaxy
- elliptical sample extraction (`EllipseSample.extract`) for each
  integration mode at several semimajor axis lengths
- model-image reconstruction with `IsophoteList.make_model_image`, with
  and without the high-order harmonics
- the scaling of the private `build_ellipse_model_c` Cython kernel
  with image size

```bash
python benchmarks/bench_isophote.py
python benchmarks/bench_isophote.py --which fit-masked --memory
python benchmarks/bench_isophote.py --which kernel --sizes 256,512,1024
```

## Morphology (`bench_morphology.py`)

Benchmarks for the `photutils.morphology` subpackage:

- the per-call cost of `data_properties`: catalog construction alone
  and with the morphological properties computed, with and without a
  mask, background, and WCS
- the scaling of `gini` with array size, with and without a mask

```bash
python benchmarks/bench_morphology.py
python benchmarks/bench_morphology.py --which gini --sizes 256,1024,4096
```

## Profiles (`bench_profiles.py`)

Benchmarks for the `photutils.profiles` subpackage:

- the per-call cost of constructing each profile class
  (`RadialProfile`, `CurveOfGrowth`, `EnsquaredCurveOfGrowth`, and
  `EllipticalCurveOfGrowth`) and computing its profile, errors, and
  areas, for each overlap method (exact, center, and subpixel)
- the scaling of the profile computation with the number of radial
  bins
- the cost of the extra lazily-computed `RadialProfile` attributes
  (`data_profile`, `gaussian_fit`, and `moffat_fit`)

```bash
python benchmarks/bench_profiles.py
python benchmarks/bench_profiles.py --which radii-scaling --n-radii-list 100,400,1600
```

## PSF photometry (`bench_psf.py`)

Benchmarks for the `photutils.psf` subpackage:

- the per-call evaluation cost of each PSF model (the functional
  models, `ImagePSF`, and `GriddedPSFModel`) on small and large
  coordinate grids
- `PSFPhotometry` versus the number of sources (with the source
  positions and fluxes given via `init_params`), with an error array
  and with a `SourceGrouper`
- finder-based `PSFPhotometry` and `IterativePSFPhotometry` in the
  `new` and `all` modes
- `PSFPhotometry` versus the PSF model type (each scene is rendered
  and fit with the same model)
- the `ImagePSF` and `GriddedPSFModel` analytic Jacobians
  (`fit_deriv`) versus the fitter's finite-difference approximation,
  with speedups
- `SourceGrouper` versus the number of sources and the minimum
  separation
- ePSF building (`extract_stars` and `EPSFBuilder`) versus the number
  of stars
- the Gaussian fitting helpers (`fit_2dgaussian` and `fit_fwhm`) on a
  single-source cutout and at many positions
- `make_random_image` versus the number of sources and the model
  cutout size

```bash
python benchmarks/bench_psf.py
python benchmarks/bench_psf.py --which photometry --n-sources-list 500,5000
```

## ePSF building (`bench_epsf_builder.py`)

Benchmarks for `EPSFBuilder` on noisy Gaussian stars with random
subpixel positions:

- a full build (total time, number of iterations, time per iteration,
  and time per star per iteration) versus the number of stars
- a full build versus the oversampling factor
- the stages of a single build iteration (residual stacking, sigma
  clipping and median, smoothing and recentering, and star fitting)
  on a converged ePSF

```bash
python benchmarks/bench_epsf_builder.py
python benchmarks/bench_epsf_builder.py --which stages --n-stars 2000
python benchmarks/bench_epsf_builder.py --which stars --oversampling 4 --fwhm 1.5
```

## PSF matching (`bench_psf_matching.py`)

Benchmarks for the `photutils.psf_matching` subpackage:

- the per-call cost of the kernel-making functions (`make_kernel`
  with and without a window, and `make_wiener_kernel` for the
  scalar, Laplacian, and biharmonic penalties)
- the scaling of the kernel computation with the PSF size
- the per-call cost of the window classes
- `resize_psf` for down- and upsampling with each spline order

```bash
python benchmarks/bench_psf_matching.py
python benchmarks/bench_psf_matching.py --which size-scaling --sizes 101,201,401
```

## Simulation (`bench_simulation.py`)

Benchmarks for the `photutils.simulation` subpackage:

- the scaling of `make_image` with the number of sources
- the scaling of `make_sources` with the number of sources,
  including the minimum-separation (KDTree) filtering
- the private `make_random_xycoords` position generator with and
  without a minimum separation
- the noise functions (`make_gaussian_noise` and `apply_poisson_noise`)
- the WCS factories (`make_wcs` and `make_gwcs`)

```bash
python benchmarks/bench_simulation.py
python benchmarks/bench_simulation.py --which model-image --n-sources-list 500,2000
```

## Detection (`bench_detection.py`)

Benchmarks for the `photutils.detection` subpackage:

- the star finder classes (`DAOStarFinder`, `IRAFStarFinder`, and
  `StarFinder`) for full detection runs and, for the DAOFIND-style
  finders, catalog-only runs with the source positions given via
  `xycoords`
- the `find_peaks` detection modes (`box_size`, `footprint`,
  `min_separation`, and centroiding)
- the fast circular (`min_separation`) peak detection versus the
  equivalent circular-footprint maximum filter (with speedups)
- concurrent `find_stars` calls on a shared `DAOStarFinder` instance
  across thread counts (with speedups relative to the first thread
  count)

Examples:

```bash
# Run everything with the default settings
python benchmarks/bench_detection.py

# Only the min-separation speedup benchmark
python benchmarks/bench_detection.py --which min-separation --radii 10,50
```

## Segmentation (`bench_segmentation.py`)

Benchmarks for the `photutils.segmentation` subpackage, using an
image of blended Gaussian-source pairs so that deblending has work to
do:

- source detection (`detect_threshold` and `detect_sources` with
  4- and 8-connectivity)
- source deblending (`deblend_sources`) across the threshold modes
  (`linear`, `exponential`, and `sinh`) and `n_processes` values
- the combined `SourceFinder` class with and without deblending
- `SegmentationImage` operations (cached properties, relabeling,
  border-label removal, square and circular source masks, and
  polygons)
- all `SourceCatalog` properties (from the catalog `properties`
  attribute, computed with convolved data, error, background, and
  WCS inputs) plus the method-based measurements (`flux_radius`,
  `circular_photometry`, `kron_photometry`, and `to_table`), each on
  a fresh catalog (times include dependent properties, e.g.,
  `centroid_win` includes the Kron flux and `flux_radius` it depends
  on)
- the `SourceCatalog` `n_threads` keyword across thread counts for
  each compiled per-source measurement (moments, segment statistics,
  centroids, perimeter, Kron and circular photometry, and flux
  radius), with the prerequisites of each measurement precomputed,
  plus the cold default `to_table` (with speedups relative to the
  first thread count)
- concurrent `SourceCatalog` measurement jobs across thread counts
  (with speedups relative to the first thread count)

Examples:

```bash
# Run everything with the default settings
python benchmarks/bench_segmentation.py

# Only the deblending benchmark with a larger image
python benchmarks/bench_segmentation.py --which deblend \
    --n-sources 4000 --n-processes 1,4,8

# Only the SourceCatalog n_threads benchmark
python benchmarks/bench_segmentation.py --which n-threads \
    --n-sources 4000 --threads 1,4,8
```

## Deblending (`bench_deblend.py`)

Benchmarks for `deblend_sources`:

- many small sources (a grid of blended Gaussian-source pairs) versus
  the number of sources, for each threshold mode
- a single large segment (a broad Gaussian envelope with superposed
  peaks) versus the segment size and the number of peaks, including
  the cost of the iterative contrast loop
- the stages of the single-source deblending pipeline
  (multithresholding, marker building, watershed, and the contrast
  loop)
- the `n_threads` keyword across thread counts
- the basin and saddle contrast criteria
- a cProfile mode (`--which profile`)
- an optional comparison against the SEP package (`--which sep`,
  which requires `sep` and is not part of `all`): photutils
  detection and deblending (with both contrast criteria) against
  `sep.extract` with and without deblending on the same scenes,
  using the SEP deblending defaults for both packages, with the
  SEP / photutils time ratios

```bash
python benchmarks/bench_deblend.py
python benchmarks/bench_deblend.py --which sep --n-sources 1000,4000 --sizes 500,1000
```

## Background (`bench_background.py`)

Benchmarks for the `photutils.background` subpackage:

- `Background2D` construction across image sizes, box sizes, and
  `n_threads` values (with speedups relative to the first
  `n_threads` value)
- full-size background and background RMS map generation
- the scalar background and background RMS estimator classes, with
  and without sigma clipping
- `LocalBackground` at many positions

Examples:

```bash
# Run everything with the default settings
python benchmarks/bench_background.py

# Only the Background2D n_threads scaling benchmark
python benchmarks/bench_background.py --which background2d \
    --sizes 2048,4096 --box-sizes 64 --n-threads 1,2,4,8
```

## Moran's I source masking (`bench_morans_i.py`)

Benchmarks for `make_morans_i_map` and `make_morans_i_mask`:

- the run time of both functions across image sizes
- the resident memory against the wall time while a source mask is
  made, sampled from a parent process and written as a plot and a CSV
  file in the `benchmarks` directory (requires the optional `psutil`
  and `matplotlib` packages)

The memory benchmark can also trace an earlier version of
`photutils/background/morans_i.py` from a git revision that needs no
compiled code (`--git-revision`) and the original implementation in a
clone of the `moransi_sourcemasking` repository (`--upstream`). All
implementations flag the same percentage of the pixels (`--percent`).

```bash
python benchmarks/bench_morans_i.py
python benchmarks/bench_morans_i.py --which memory --memory-size 8192
python benchmarks/bench_morans_i.py --which memory \
    --git-revision <revision> --upstream ~/moransi_sourcemasking
```

## WCS helpers (`bench_wcs_helpers.py`)

Benchmarks for the local WCS helper functions in
`photutils.utils._wcs_helpers` and the public pixel-area functions:

- the per-call cost of the scalar helpers (local Jacobian, mean-scale
  and SVD conversions) on astropy TAN, TAN-SIP, and gwcs transforms
- the vectorized helpers versus the number of positions, with the
  speedup over a per-source loop of the scalar mean-scale helper
- `compute_pixel_area_map` versus image size and coarse-grid step
- the aperture `to_pixel` and `to_sky` conversions that use the
  helpers, including the circular apertures with `as_ellipse=True`

```bash
python benchmarks/bench_wcs_helpers.py
python benchmarks/bench_wcs_helpers.py --which vectorized --n-positions 1000,100000
```

## SourceCatalog errors (`mc_catalog_err.py`)

Monte Carlo verification of the `SourceCatalog` error properties (a
validation script rather than a timing benchmark):

- the pixel-to-sky error covariance transport shared by the isophotal,
  windowed, and quadratic sky centroid errors, checked against the
  scatter of pixel positions drawn from a known covariance and
  converted with the high-level WCS interface, on rotated, sheared,
  swapped-axis, SIP, near-pole, and gwcs transforms
- the end-to-end errors of the isophotal, windowed, and quadratic
  centroids in pixel and sky coordinates and of the segment and Kron
  fluxes, checked against the scatter of the measured values over many
  noise realizations of a Gaussian source on a sheared, anisotropic
  WCS

`SourceCatalog` zeroes negative data values within a segment before
computing moments, so a segment that extends into wings below the
noise gives a clipped isophotal centroid whose reported (linear) error
is a few percent high. The defaults keep the segment edge well above
the noise; `--radius 8` with the default amplitude shows the effect.
The quadratic centroid error is a delta-method linearization evaluated
at the noisy peak fit, so it is several percent high when the peak is
only a few tens of sigma above the noise (`--amplitude 40`). The Kron
flux scatter also includes the variation of the measured Kron
aperture, which the reported error does not propagate.

```bash
python benchmarks/mc_catalog_err.py
python benchmarks/mc_catalog_err.py --which end-to-end --radius 8 --amplitude 40
```

## PSF photometry errors (`mc_psf_err.py`)

Monte Carlo verification of the `PSFPhotometry` parameter errors (a
validation script rather than a timing benchmark). The reported flux
and position errors and the reported covariance between the x and y
positions are checked against the scatter of the fitted values over
many noise realizations of an elliptical, rotated Gaussian PRF, for:

- an isolated source
- a pair of sources fitted as one group whose `fit_shape` regions do
  not overlap
- a blended pair fitted as one group whose `fit_shape` regions overlap,
  at a separation set with `--separation`

A pixel in the `fit_shape` regions of both sources of a group is a
single measurement. A group fit that counts it once for each source
reports errors that are too small, which shows up as ratios of the
Monte Carlo scatter to the reported error well above one for the
blended pair.

```bash
python benchmarks/mc_psf_err.py
python benchmarks/mc_psf_err.py --which blended --separation 2,2
```

## Isophote errors (`mc_isophote_err.py`)

Monte Carlo verification of the errors reported by `photutils.isophote`
(a validation script rather than a timing benchmark). An elliptical
galaxy with an exponential profile is simulated many times with
Gaussian noise, and at a few fixed semimajor axis lengths the scatter
of each measured value is compared with its mean reported error, for
each integration mode:

- the mean intensity, local radial gradient, and third and fourth
  harmonic amplitude errors of the image measured along the true
  ellipses with `Ellipse.measure_isophotes`
- the same errors and the center, ellipticity, and orientation errors
  of isophotes fitted with `Ellipse.fit_isophote`, starting from the
  true ellipses

The isophote errors come from the rms scatter of the intensities
sampled along the ellipse and from the covariance of the harmonic
fits, which take the scatter of the samples to be noise. The errors
take into account the pixels shared by the `'bilinear'` and
`'nearest_neighbor'` samples, and the ratios of the Monte Carlo
scatter to the reported error are consistent with one for a fixed
ellipse in all four modes. Errors that treat the samples as
independent are about 20% too small in the `'bilinear'` mode. The
ratios are not one in these cases:

- `intensity_err` does not include the uncertainty of the fitted
  geometry, so the intensity ratio of a fitted isophote is 1.8 to 1.9
- the local gradient is a difference over a 10% larger ellipse, which
  is shallower than the derivative for a profile that flattens
  outward, and the geometry errors are too large by the same factor,
  which is printed below each table (the second example below shows a
  15% effect)
- where the model changes across a pixel by more than the noise, the
  rms of the `'nearest_neighbor'`, `'mean'`, and `'median'` samples
  includes the scatter from where the pixels fall along the path, and
  their reported errors are larger than the noise scatter
  (`--amplitude 120` gives ratios of 0.4 to 0.85)
- where the errors move the ellipse by a large fraction of a pixel,
  the fitted geometry scatters less than a linear response to the
  noise would give (`--amplitude 4` gives ratios of 0.8 to 0.9)
- the `'nearest_neighbor'` gradient of a small ellipse comes from
  few pixels, and at a semimajor axis length of 10 pixels its relative
  error is about 40%. The harmonic amplitudes are divided by the
  gradient, which then scatters too far from linear for the error
  formulas, and their ratios are 0.86 to 0.93 (`--sma 10 15 20`)

The output starts with a short guide to these effects, and each table
has an `expected` column, the ratio predicted for the simulated scene
from all of them except the nonlinear response of faint isophotes,
the fits that stop at the maximum number of iterations, and the small
`'nearest_neighbor'` ellipses. The pixel sampling term is measured on
the noiseless image, except in the `'median'` mode, which is not
linear in the pixel values.

```bash
python benchmarks/mc_isophote_err.py
python benchmarks/mc_isophote_err.py --r-eff 20 --amplitude 100 --sma 10 20 40
python benchmarks/mc_isophote_err.py --which fixed --amplitude 120
```

## Utils (`bench_utils.py`)

Benchmarks for the `photutils.utils` subpackage:

- `ImageDepth` versus the number of apertures, in the overlapping
  and nonoverlapping modes
- concurrent `ImageDepth` calls on a shared instance across thread
  counts (with speedups relative to the first thread count)
- `ShepardIDWInterpolator` construction and evaluation versus the
  numbers of data points, query positions, and neighbors
- cutout generation with `_make_cutouts` and `CutoutImage`
- `calc_total_error` versus image size, with scalar and 2D gains
- the NaN-ignoring statistics functions on float64 (bottleneck) and
  float32 (NumPy) arrays

Examples:

```bash
# Run everything with the default settings
python benchmarks/bench_utils.py

# Only the ImageDepth thread-scaling benchmark
python benchmarks/bench_utils.py --which depth-threads --threads 1,4,8
```
