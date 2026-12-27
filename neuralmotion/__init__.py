"""Text in, clean character animation out. The parts:

library, get        ready movements, made by rules
clean, report       feet that stand, limbs out of body and floor, joints in their range; and the numbers that show it
faults              whether a movement is good enough on a body, and if not, why
convert             BVH, glTF and what NVIDIA ARDY gives, into the common format
edit, loops, limbs  cutting, joining, mirroring, blending; loops without a seam; hands that reach their target
rules               walking, sitting, using things ... for any character, with numbers to turn
generate            a movement from a sentence, with an ARDY that you have installed"""

from . import apart, check, convert, edit, limbs, limits, loops, rules
from .check import faults
from .clean import clean, jolts, report
from .generate import generate
from .library import get, library, like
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
]
