# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Documentation build configuration file.

This file is execfile()d with the current directory set to its
containing dir.

Note that not all possible configuration values are present in this
file.

All configuration values have a default. Some values are defined in the
global Astropy configuration which is loaded here before anything else.
See astropy.sphinx.conf for which values are set there.
"""

import os
import sys
import tomllib
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from sphinx.util import logging

logger = logging.getLogger(__name__)

try:
    from sphinx_astropy.conf.v3 import *  # noqa: F403
    from sphinx_astropy.conf.v3 import extensions
except ImportError:
    msg = ('The documentation requires the sphinx-astropy package to be '
           'installed. Please install the "docs" requirements.')
    logger.error(msg)
    sys.exit(1)

# Get configuration information from pyproject.toml
with (Path(__file__).parents[1] / 'pyproject.toml').open('rb') as fh:
    project_meta = tomllib.load(fh)['project']

# -- Plot configuration -------------------------------------------------------
plot_rcparams = {
    'axes.labelsize': 'large',
    'figure.figsize': (6, 6),
    'figure.subplot.hspace': 0.5,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'none',
}
plot_apply_rcparams = True
plot_html_show_source_link = True
plot_formats = ['png', 'hires.png', 'pdf', 'svg']
# Don't use the default - which includes a numpy and matplotlib import
plot_pre_code = ''

# -- General configuration ----------------------------------------------------
# By default, highlight as Python 3.
highlight_language = 'python3'

# If your documentation needs a minimal Sphinx version, state it here.
needs_sphinx = '8.2'  # keep in sync with pyproject.toml

# Extend astropy intersphinx_mapping with packages we use here
intersphinx_mapping.update(  # noqa: F405
    {'gwcs': ('https://gwcs.readthedocs.io/en/latest/', None),
     'regions': ('https://astropy-regions.readthedocs.io/en/stable/', None),
     'shapely': ('https://shapely.readthedocs.io/en/stable/', None),
     })

# Exclude astropy intersphinx_mapping for unused packages
del intersphinx_mapping['h5py']  # noqa: F405

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# .inc.rst mean *include* files, don't have sphinx process them
# exclude_patterns += ["_templates", "_pkgtemplate.rst", "**/*.inc.rst"]

extensions += [
    'sphinx_design',
    'sphinx_reredirects',
]

redirects = {
    'user_guide/datasets': 'simulation.html',
    'user_guide/epsf': 'epsf_building.html',
    'user_guide/isophote_faq': 'isophote.html',
    'user_guide/profiles': 'radial_profiles.html',
}

# This is added to the end of RST files - a good place to put
# substitutions to be used globally.
rst_epilog = """
.. _Astropy: https://www.astropy.org/
"""

# -- Project information ------------------------------------------------------
project = project_meta['name']
author = project_meta['authors'][0]['name']
project_copyright = f'2011-{datetime.now(tz=UTC).year}, {author}'
github_project = 'astropy/photutils'

# The version info for the project you're documenting, acts as
# replacement for |version| and |release|, also used in various other
# places throughout the built documents.

# The full version, including alpha/beta/rc tags.
release = metadata.version(project)
# The short X.Y version.
version = '.'.join(release.split('.')[:2])
dev = 'dev' in release

# The heading above the newest "What's New" page in the release notes
# index depends on whether this is a development or a release build.
whatsnew_heading = 'Development Version' if dev else 'Current Release'
rst_epilog += f"""
.. |whatsnew_heading| replace:: {whatsnew_heading}
"""

# -- Options for HTML output --------------------------------------------------

html_theme_options = {
    'navigation_with_keys': False,
    'use_edit_page_button': False,
    'logo': {
        'image_light': 'photutils_logo_light_plain_path.svg',
        'image_dark': 'photutils_logo_dark_plain_path.svg',
    },
    # Alternate way to set the logo
    # 'github_url': 'https://github.com/astropy/photutils',
    'icon_links': [
        {'name': 'GitHub',
         'url': 'https://github.com/astropy/photutils',
         'icon': 'fa-brands fa-github',
         'type': 'fontawesome',
         },
    ],
    'pygments_dark_style': 'nord',
}

html_title = f'{project} {release}'
html_show_sourcelink = False
html_favicon = os.path.join('_static', 'photutils_logo.ico')
html_static_path = ['_static']
templates_path = ['_templates']
html_css_files = ['custom.css']  # path relative to _static

# Output file base name for HTML help builder.
htmlhelp_basename = project + 'doc'

# Set canonical URL from the Read the Docs Domain
html_baseurl = os.environ.get('READTHEDOCS_CANONICAL_URL', '')

# A dictionary of values to pass into the template engine's context for
# all pages.
html_context = {
    'default_mode': 'light',
    'to_be_indexed': ['stable', 'latest'],
    'is_development': dev,
    'github_user': 'astropy',
    'github_repo': 'photutils',
    'github_version': 'main',
    'doc_path': 'docs',
    # Tell Jinja2 templates the build is running on Read the Docs
    'READTHEDOCS': os.environ.get('READTHEDOCS', '') == 'True',
}

# Fix size of inheritance diagrams (e.g., PSF diagram was cut off)
inheritance_graph_attrs = {'size': '""'}

# -- Options for LaTeX output -------------------------------------------------
# Grouping the document tree into LaTeX files. List of tuples (source
# start file, target name, title, author, documentclass [howto/manual]).
latex_documents = [('index', project + '.tex', project + ' Documentation',
                    author, 'manual')]

# -- Options for manual page output -------------------------------------------
# One entry per manual page. List of tuples (source start file, name,
# description, authors, manual section).
man_pages = [('index', project.lower(), project + ' Documentation',
              [author], 1)]

# -- Resolving issue number to links in changelog -----------------------------
github_issues_url = f'https://github.com/{github_project}/issues/'

# -- Turn on nitpicky mode for sphinx (to warn about references not found) ----
nitpicky = True

# Some warnings are impossible to suppress, and you can list specific
# references that should be ignored in a nitpick-exceptions file which
# should be inside the docs/ directory. The format of the file should be:
#
# <type> <class>
#
# For example:
#
# py:class astropy.io.votable.tree.Element
# py:class astropy.io.votable.tree.SimpleElement
# py:class astropy.io.votable.tree.SimpleElementWithContent
#
# Uncomment the following lines to enable the exceptions:
nitpick_ignore = []
nitpick_filename = 'nitpick-exceptions.txt'
if os.path.isfile(nitpick_filename):
    with open(nitpick_filename) as fh:
        for line in fh:
            if line.strip() == '' or line.startswith('#'):
                continue
            dtype, target = line.split(None, 1)
            target = target.strip()
            nitpick_ignore.append((dtype, target))

# -- Options for linkcheck output ---------------------------------------------
linkcheck_retry = 5
linkcheck_ignore = [
    'http://data.astropy.org',
    r'https://github\.com/astropy/photutils/(?:issues|pull)/\d+',
    r'https://ui\.adsabs\.harvard\.edu/.*',  # 405 Client Error
    r'https://scixplorer\.org/.*',  # 405 Client Error
    # Zenodo/doi: 403 Client Error: Forbidden for url
    r'https://zenodo.org/records/*',
    r'https://doi.org/*',
]
linkcheck_timeout = 180


# -- Hide private base classes from the rendered "Bases:" line ----------------
def _public_ancestors(cls):
    """
    Yield the nearest public ancestors of a private base class.

    Parameters
    ----------
    cls : type
        The private base class to resolve.

    Yields
    ------
    ancestor : type
        Each nearest public ancestor of ``cls``, in method resolution
        order. Private ancestors are replaced by their own nearest
        public ancestors.
    """
    for base in cls.__bases__:
        if base.__name__.startswith('_'):
            yield from _public_ancestors(base)
        else:
            yield base


def _hide_private_bases(app, name, obj, options, bases):  # noqa: ARG001
    """
    Replace private base classes with their nearest public ancestors.

    A private base class is rendered as unlinked plain text in the
    "Bases:" line of a class page, because it has no documentation to
    link to. This handler substitutes the nearest public ancestors
    instead, so that implementation-detail mixins and common base
    classes stay out of the public API documentation.

    Parameters
    ----------
    app : `sphinx.application.Sphinx`
        The Sphinx application object.

    name : str
        The fully qualified name of the class being documented.

    obj : type
        The class being documented.

    options : `sphinx.ext.autodoc.Options`
        The options given to the class directive.

    bases : list of type
        The base classes to render. This list is modified in place.
    """
    public = []
    for base in bases:
        replacements = ([base] if not base.__name__.startswith('_')
                        else _public_ancestors(base))
        for cls in replacements:
            if cls not in public:
                public.append(cls)

    # Drop the implicit object base unless it is the only one left
    if len(public) > 1:
        public = [cls for cls in public if cls is not object]

    bases[:] = public


# -- Grouped API summaries of SourceCatalog ----------------------------------
# The attribute and method summaries of the SourceCatalog API page are
# grouped by family, in this order, before the alphabetical summaries.
# The class template in _templates/autosummary_core/class.rst includes
# the files written by _write_sourcecatalog_summaries. Every public
# attribute and method must be in exactly one family, otherwise the
# build fails.
SOURCECATALOG_ATTRIBUTE_GROUPS = {
    'Catalog': (
        'label', 'labels', 'n_labels', 'isscalar', 'slices', 'properties',
        'custom_properties', 'flags'),
    'Bounding boxes': (
        'bbox', 'bbox_xmin', 'bbox_xmax', 'bbox_ymin', 'bbox_ymax',
        'sky_bbox_ll', 'sky_bbox_lr', 'sky_bbox_ul', 'sky_bbox_ur'),
    'Cutouts': (
        'data_cutout', 'data_cutout_masked', 'conv_data_cutout',
        'conv_data_cutout_masked', 'error_cutout', 'error_cutout_masked',
        'background_cutout', 'background_cutout_masked', 'segment_cutout',
        'segment_cutout_masked'),
    'Pixel values': (
        'min_value', 'max_value', 'min_value_index', 'max_value_index',
        'min_value_xindex', 'min_value_yindex', 'max_value_xindex',
        'max_value_yindex', 'cutout_min_value_index',
        'cutout_max_value_index'),
    'Background': (
        'background_sum', 'background_mean', 'background_centroid',
        'local_background', 'local_background_aperture'),
    'Isophotal centroids': (
        'centroid', 'x_centroid', 'y_centroid', 'cutout_centroid',
        'sky_centroid', 'sky_centroid_icrs', 'centroid_err',
        'x_centroid_err', 'y_centroid_err', 'centroid_err_covariance',
        'centroid_err_covariance_xy', 'sky_centroid_err',
        'sky_centroid_lon_err', 'sky_centroid_lat_err',
        'sky_centroid_err_covariance', 'sky_centroid_err_covariance_lon_lat'),
    'Windowed centroids': (
        'centroid_win', 'x_centroid_win', 'y_centroid_win',
        'cutout_centroid_win', 'sky_centroid_win', 'centroid_win_err',
        'x_centroid_win_err', 'y_centroid_win_err',
        'centroid_win_err_covariance', 'centroid_win_err_covariance_xy',
        'sky_centroid_win_err',
        'sky_centroid_win_lon_err', 'sky_centroid_win_lat_err',
        'sky_centroid_win_err_covariance',
        'sky_centroid_win_err_covariance_lon_lat',
        'centroid_win_fallback'),
    'Quadratic centroids': (
        'centroid_quad', 'x_centroid_quad', 'y_centroid_quad',
        'cutout_centroid_quad', 'sky_centroid_quad', 'centroid_quad_err',
        'x_centroid_quad_err', 'y_centroid_quad_err',
        'centroid_quad_err_covariance', 'centroid_quad_err_covariance_xy',
        'sky_centroid_quad_err', 'sky_centroid_quad_lon_err',
        'sky_centroid_quad_lat_err', 'sky_centroid_quad_err_covariance',
        'sky_centroid_quad_err_covariance_lon_lat', 'centroid_quad_fallback'),
    'Isophotal shape': (
        'moments', 'moments_central', 'covariance', 'covariance_xx',
        'covariance_xy', 'covariance_yy', 'covariance_eigvals',
        'inertia_tensor', 'semimajor_axis', 'semiminor_axis', 'fwhm',
        'orientation', 'sky_orientation', 'eccentricity', 'elongation',
        'ellipticity', 'ellipse_cxx', 'ellipse_cxy', 'ellipse_cyy'),
    'Size and morphology': (
        'area', 'segment_area', 'equivalent_radius', 'perimeter', 'gini'),
    'Segment photometry': (
        'segment_flux', 'segment_flux_err', 'segment_flux_area'),
    'Kron photometry': (
        'kron_radius', 'kron_radius_measured', 'kron_aperture', 'kron_flux',
        'kron_flux_err'),
    'Adaptive moments': (
        'centroid_adaptive', 'x_centroid_adaptive', 'y_centroid_adaptive',
        'centroid_adaptive_err', 'x_centroid_adaptive_err',
        'y_centroid_adaptive_err', 'centroid_adaptive_err_covariance',
        'centroid_adaptive_err_covariance_xy', 'cutout_centroid_adaptive',
        'sky_centroid_adaptive', 'sky_centroid_adaptive_err',
        'sky_centroid_adaptive_lon_err', 'sky_centroid_adaptive_lat_err',
        'sky_centroid_adaptive_err_covariance',
        'sky_centroid_adaptive_err_covariance_lon_lat',
        'covariance_adaptive', 'sigma_adaptive', 'semimajor_axis_adaptive',
        'semiminor_axis_adaptive', 'orientation_adaptive',
        'sky_orientation_adaptive', 'e1_adaptive', 'e2_adaptive',
        'flux_adaptive', 'flux_adaptive_err', 'rho4_adaptive',
        'adaptive_status', 'masked_fraction_adaptive', 'n_iter_adaptive'),
}
SOURCECATALOG_METHOD_GROUPS = {
    'Catalog': (
        'to_table', 'select_label', 'select_labels', 'copy', 'add_property',
        'remove_property', 'remove_properties', 'rename_property',
        'release_cache', 'decode_flags', 'make_cutouts'),
    'Circular aperture photometry': (
        'circular_photometry', 'make_circular_apertures',
        'plot_circular_apertures'),
    'Kron photometry': (
        'kron_photometry', 'make_kron_apertures', 'plot_kron_apertures'),
    'Flux radius': (
        'flux_radius',),
    'Adaptive moments': (
        'make_adaptive_apertures', 'plot_adaptive_apertures'),
}


def _check_groups(groups, names, kind):
    """
    Check that every name is in exactly one group.

    Parameters
    ----------
    groups : dict
        The groups, as a mapping of group title to a tuple of names.

    names : set of str
        The public names of the class.

    kind : str
        The kind of the names (e.g., ``'attribute'``), for the error
        message.

    Raises
    ------
    sphinx.errors.ExtensionError
        If a name is missing from the groups, is in more than one
        group, or is not a public name of the class.
    """
    from sphinx.errors import ExtensionError

    grouped = [name for members in groups.values() for name in members]
    duplicates = sorted({name for name in grouped if grouped.count(name) > 1})
    missing = sorted(names - set(grouped))
    unknown = sorted(set(grouped) - names)
    problems = []
    if missing:
        problems.append(f'Missing from the groups: {missing}.')
    if duplicates:
        problems.append(f'In more than one group: {duplicates}.')
    if unknown:
        problems.append(f'Not public {kind}s of SourceCatalog: {unknown}.')
    if problems:
        msg = (f'The SourceCatalog {kind} groups in conf.py are out of '
               'date. ' + ' '.join(problems))
        raise ExtensionError(msg)


def _write_sourcecatalog_summaries(app):
    """
    Write the grouped attribute and method summaries of SourceCatalog.

    The summaries are included by the class template of the
    SourceCatalog API page. The attributes and methods are found as in
    sphinx-automodapi, which treats the public callable class members
    as methods and the others as attributes.

    Parameters
    ----------
    app : `sphinx.application.Sphinx`
        The Sphinx application object.
    """
    from photutils.segmentation import SourceCatalog

    attributes = set()
    methods = set()
    for name in dir(SourceCatalog):
        if not name.startswith('_'):
            is_method = callable(getattr(SourceCatalog, name))
            (methods if is_method else attributes).add(name)
    _check_groups(SOURCECATALOG_ATTRIBUTE_GROUPS, attributes, 'attribute')
    _check_groups(SOURCECATALOG_METHOD_GROUPS, methods, 'method')

    # The entries are relative to the current module of the class page
    api_dir = Path(app.srcdir) / 'api'
    api_dir.mkdir(exist_ok=True)
    for kind, groups in (('attributes', SOURCECATALOG_ATTRIBUTE_GROUPS),
                         ('methods', SOURCECATALOG_METHOD_GROUPS)):
        lines = [f'.. rubric:: {kind.capitalize()} Summary', '']
        for title, members in groups.items():
            lines += [f'**{title}**', '', '.. autosummary::', '']
            lines += [f'   ~SourceCatalog.{member}' for member in members]
            lines.append('')
        path = api_dir / f'photutils.segmentation.SourceCatalog.{kind}.inc'
        text = '\n'.join(lines)
        # Rewrite the file only if it changed, so that Sphinx does not
        # rebuild the page on every run
        if not path.exists() or path.read_text() != text:
            path.write_text(text)


def setup(app):
    """
    Connect the photutils-specific Sphinx event handlers.

    Parameters
    ----------
    app : `sphinx.application.Sphinx`
        The Sphinx application object.
    """
    app.connect('autodoc-process-bases', _hide_private_bases)
    app.connect('builder-inited', _write_sourcecatalog_summaries)
