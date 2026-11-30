"""Shared figure style for the paper.

Importing this module (before any figure is made):
* doubles every font size, including sizes passed explicitly as ``fontsize=``,
  so that text stays legible when a figure is scaled to the page width;
* omits figure-level titles (``fig.suptitle``), since each figure in the paper
  has a caption;
* saves figures with a tight bounding box.
"""
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.figure as _mfig

FONT_SCALE = 2.0

_set_size = font_manager.FontProperties.set_size


def _scaled_set_size(self, size):
    _set_size(self, size)
    self._size = self._size * FONT_SCALE


font_manager.FontProperties.set_size = _scaled_set_size

_mfig.Figure.suptitle = lambda self, *a, **k: None

_savefig = _mfig.Figure.savefig


def _savefig_tight(self, *a, **k):
    k.setdefault("bbox_inches", "tight")
    k.setdefault("pad_inches", 0.08)
    return _savefig(self, *a, **k)


_mfig.Figure.savefig = _savefig_tight
