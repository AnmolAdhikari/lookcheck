"""lookcheck: is your image model looking at the right thing?

Finds "Clever Hans" shortcuts in any image classifier: fixed spots (watermarks, tags, logos), backgrounds
that give the label away, and texture or colour used instead of shape, with proper statistical controls.
"""

from ._data import make_shapes
from ._images import boxes_to_masks
from ._model import from_keras, from_torch
from ._scan import Report, scan

__version__ = "0.1.0"
__all__ = ["scan", "Report", "from_torch", "from_keras", "make_shapes", "boxes_to_masks", "__version__"]
