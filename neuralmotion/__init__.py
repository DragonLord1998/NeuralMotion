"""Text in, clean character animation out. The parts:

library, get        ready movements, made by rules
wishes              which movement a home asks for, and which file does it; with library all that a page needs, with NumPy alone
fit                 a ready movement for another body, seat or tap, in small pieces; also in a page, with NumPy alone
homes               movements to measure for a whole home
clean, report       feet that stand, limbs out of body and floor, joints in their range; and the numbers that show it
faults              whether a movement is good enough on a body, and if not, why
convert             BVH, glTF and what NVIDIA ARDY gives, into the common format
edit, loops, limbs  cutting, joining, mirroring, blending; loops without a seam; hands that reach their target
rules               walking, sitting, using things ... for any character, with numbers to turn
generate            a movement from a sentence, with an ARDY that you have installed"""

from importlib.util import find_spec

from . import wishes
from .library import get, library, like

# a page has only a few parts of SciPy, enough to find and to load movements. What makes and measures them needs all of it
if find_spec("scipy") and find_spec("scipy.ndimage"):
    from . import apart, check, convert, edit, homes, limbs, limits, loops, rules
    from .check import faults
    from .clean import clean, jolts, report
    from .generate import generate
    from .limbs import reach
    from .rules import make

__version__ = "0.1.0"
__all__ = [
    "apart",
    "check",
    "clean",
    "convert",
    "edit",
    "faults",
    "generate",
    "get",
    "homes",
    "jolts",
    "library",
    "like",
    "limbs",
    "limits",
    "loops",
    "make",
    "reach",
    "report",
    "rules",
    "wishes",
]
