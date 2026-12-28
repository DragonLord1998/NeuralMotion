"""Where things lie in a hand. The numbers are those of NeuralHome (tools/layouts/grips.py), which draws the things and closes the fingers; so
a pen writes on the desk and a stick runs through both hands.

A place in a hand is metres from the wrist, for somebody 1.7 m tall: along the fingers, out of the palm, towards the thumb. Directions are given
the same way, so everything here is right for both hands."""

import numpy as np

from .turns import frame, turned, unit

USUAL = 1.7
PEN = [0.123, 0.081, -0.016]  # its tip
KNIFE = [[0.128, 0.103, 0.012], [0.174, 0.160, 0.055], [0.221, 0.216, 0.098]]  # its edge, from the handle to the tip
BLADE = [0.548, 0.668, 0.504], [0.199, 0.481, -0.854]  # where the blade points, and where it cuts
STICK = [0.078, 0.037, 0], [-0.3, -0.15, 0.94]  # a place in it, and where it goes up: the lower hand of a broom
END = [0.084, 0.042, 0], [-0.15, -0.87, 0.45]  # and the upper hand, which lies on its end
OPEN = [0.075, 0.026, 0]  # what lies on the open palm
BRISTLES = [0.137, 0.077, -0.005], [0.288, 0.895, 0.341], [-0.531, -0.148, 0.834]  # of a toothbrush, where they look, and its handle goes
CUP = [0.083, 0.060, -0.007], [-0.886, 0.465, -0.043]  # its handle, and where the front of the cup is, a quarter turn from the handle
APPLE = [0.082, 0.052, 0.007]  # its middle
# the strings of a ukulele, where its neck goes on, and where they look: it lies on the palm across the fingers, the thumb behind it
NECK = [0.085, 0.034, 0], [0, 0, 1], [0.87, -0.50, 0]


def axes(s, way, up):
    """where fingers, palm and thumb point in the room, in columns, for a hand held like this"""
    F = unit(np.atleast_2d(np.asarray(way, float)))
    up = np.asarray(up, float)
    B = unit(up - F * (up * F).sum(-1, keepdims=True))
    return np.stack((F, -B, np.cross(F, -B) * (1 if s == "r" else -1)), -1)


def palm_for(body, s, place, inside, way, up):
    """where the palm has to be so that this place in the hand is at that place of the room"""
    x, y, z = body.palm(s)
    own = np.array([abs(x), -y, z])
    return np.asarray(place, float) + axes(s, way, up) @ (own - np.asarray(inside, float) * body.c.height / USUAL)


def held_along(s, first, second, to_first, to_second):
    """way and up of a hand in which the direction `first` points to `to_first`, and `second` as well as it can to `to_second`"""
    side = np.array([1, 1, 1 if s == "r" else -1])  # as a right hand would see it
    to_first, to_second = np.broadcast_arrays(np.atleast_2d(np.asarray(to_first, float)), np.asarray(to_second, float))
    M = frame(to_first, to_second) @ frame(np.array([first]) * side, np.array([second]) * side)[0].T
    return M[..., 0], -M[..., 1]


# ---- at the mouth ----
def drinks(body, s, way, up):
    """from the lips to the palm, when the lips are at the rim of a cup. It stays upright however the hand is turned, and tips at the mouth"""
    front = (axes(s, way, up) @ CUP[1])[0]
    x = unit(np.array([front[2], 0, -front[0]]))  # to the side of the handle
    tip = turned(np.radians(35) * np.array([-1.0, 0, 0]))  # towards somebody who looks to +z
    rim = tip @ (np.array([0, 0.040, 0]) - 0.060 * x + [0, 0, -0.040])  # its nearest place, from the handle
    return palm_for(body, s, -rim, CUP[0], way, up)[0]


def bites(body, s, way, up):
    """the same for an apple"""
    return palm_for(body, s, [0, 0, 0.037], APPLE, way, up)[0]
