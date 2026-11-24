This folder contains data files used for testing the
`photutils.isophote` subpackage.

These FITS tables contain the results of running the
stsdas$analysis/isophote task 'ellipse' on simulated images. The tests
regenerate these images with ``make_test_image`` using a position angle
of 45 degrees and a noise standard deviation of 1e-12 (synth_highsnr)
or 1e-6 (synth).
