# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Subpackage containing tools for making simulated images.

These tools are typically used in examples, tutorials, and tests, but
can also be used for general data analysis or exploration.

The simulations are simple and idealized. They are not a substitute for
an instrument simulator that models a specific telescope and detector.
"""

from .distributions import *  # noqa: F403
from .images import *  # noqa: F403
from .models import *  # noqa: F403
from .noise import *  # noqa: F403
from .sources import *  # noqa: F403
from .wcs import *  # noqa: F403
