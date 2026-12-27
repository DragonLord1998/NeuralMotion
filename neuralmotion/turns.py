"""Small tools for turns and for things that change over time. Everything works on whole movements at once: the first axis is the picture."""

import numpy as np
from nce.motion import matrices, same  # noqa: F401 (used from here by the other files)
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

UP = np.array([0.0, 1.0, 0.0])


# ---- directions and turns ----
def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def turned(v):
    """matrices of rotation vectors, any shape"""
    v = np.asarray(v, float)
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(*v.shape[:-1], 3, 3)


def vectors(R):
    """rotation vectors of matrices, the short way round"""
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(*R.shape[:-2], 3)


def quats(R):
    """x, y, z, w of matrices; from picture to picture without a change of sign"""
    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(*R.shape[:-2], 4)
    return steady(q) if q.ndim == 3 else q


def steady(q):
    """q and -q are the same turn: here every picture takes the one that is closer to the picture before"""
    flip = np.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0)
    return q * np.concatenate((np.ones((1, *flip.shape[1:])), np.cumprod(flip, 0)))[..., None]


def back(R):
    return np.swapaxes(R, -1, -2)


def between(a, b, f):
    """from turns a to turns b; f: 0 to 1"""
    return turned(vectors(b @ back(a)) * np.asarray(f)[..., None]) @ a


def arc(a, b):
    """the shortest turns from directions a to directions b"""
    a, b = unit(a), unit(b)
    n = np.cross(a, b)
    s = np.linalg.norm(n, axis=-1, keepdims=True)
    side = np.cross(a, np.where(np.abs(a[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]))  # exactly the other way: round any axis
    n = np.where(s > 1e-9, n / np.maximum(s, 1e-12), unit(side))
    return turned(n * np.arctan2(s, (a * b).sum(-1, keepdims=True)))


def yaw(a):
    return turned(np.asarray(a, float)[..., None] * UP)


def heading(R):
    """which way the z axis of a bone looks, seen from above: 0 along +z, growing towards +x"""
    return np.arctan2(R[..., 0, 2], R[..., 2, 2])


def frame(way, pole):
    """axes along `way`, with the third one as near to `pole` as can be"""
    d = unit(way)
    n = unit(np.cross(d, pole))
    return np.stack((d, n, np.cross(d, n)), -1)


# ---- over time ----
def ramp(t):
    """0 to 1, without a jolt at either end"""
    t = np.clip(t, 0, 1)
    return t * t * t * (10 + t * (6 * t - 15))


def course(t, *marks):
    """a way through marks (time, place, speed, acceleration), without a jump in any of the three"""
    t = np.asarray(t, float)
    out = np.where(t < marks[0][0], marks[0][1], marks[-1][1]).astype(float)
    for (a, p, v, f), (b, q, w, g) in zip(marks, marks[1:]):
        k, d = (t >= a) & (t <= b), b - a
        u, v, w, f, g = (t[k] - a) / d, v * d, w * d, f * d * d, g * d * d
        far = q - p - v - f / 2
        gain, turn = w - v - f, g - f
        out[k] = p + u * (
            v + u * (f / 2 + u * (10 * far - 4 * gain + turn / 2 + u * (-15 * far + 7 * gain - turn + u * (6 * far - 3 * gain + turn / 2))))
        )
    return out


def above(x, least, wide=0.02):
    """the larger of the two, without a corner where they cross; within `wide` of it a little more"""
    d = np.maximum(wide - np.abs(x - least), 0)
    return np.maximum(x, least) + d * d / (4 * wide)


def soft(x, wide, loop=False):
    """smooths over `wide` pictures. The ends of a plain movement keep their value and direction; a loop has no ends"""
    x = np.asarray(x, float)
    if wide <= 0 or len(x) < 3:
        return x.copy()
    if loop:
        return gaussian_filter1d(x, wide, axis=0, mode="wrap")
    n = min(int(4 * wide) + 1, len(x) - 1)
    a, b = 2 * x[:1] - x[n:0:-1], 2 * x[-1:] - x[-2 : -n - 2 : -1]
    return gaussian_filter1d(np.concatenate((a, x, b)), wide, axis=0)[n : n + len(x)]


def spans(on, least=3, loop=False):
    """[(from, to), ...] where `on` is true. Gaps and stretches shorter than `least` do not count.
    In a loop a stretch may run over the seam; then `to` is larger than the number of pictures"""
    on, n = np.asarray(on, bool).copy(), len(on)
    if on.all() or not on.any():
        return [(0, n)] if on.all() else []
    shift = 0
    if loop:  # begin right after a stretch, so that no stretch and no gap is cut in two
        shift = int(np.argmax(~on & np.roll(on, 1)))
        on = np.roll(on, -shift)
    for value in (False, True):  # first the gaps, then the stretches
        edge = np.flatnonzero(np.diff(np.r_[-1, on.astype(int), -1]))
        for a, b in zip(edge[:-1], edge[1:]):
            if on[a] == value and b - a < least and (loop or (a > 0 and b < n)):
                on[a:b] = not value
    edge = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return [(int(a) + shift, int(b) + shift) for a, b in zip(edge[::2], edge[1::2])]


def filled(values, known, loop=False):
    """values where they are known, going over smoothly from one stretch to the next in between"""
    n, values = len(values), np.asarray(values, float)
    k = np.flatnonzero(known)
    if not len(k):
        return np.zeros_like(values)
    t = np.arange(n)
    if loop:
        k = np.r_[k[-1] - n, k, k[0] + n]
    low = np.clip(np.searchsorted(k, t, side="right") - 1, 0, len(k) - 1)
    a, b = k[low], k[np.minimum(low + 1, len(k) - 1)]
    a, b = np.where(t < k[0], k[0], a), np.where(t < k[0], k[0], b)
    f = ramp((t - a) / np.maximum(b - a, 1)).reshape(-1, *[1] * (values.ndim - 1))
    return values[a % n] + (values[b % n] - values[a % n]) * f


def resample(x, at, loop=False):
    """x at pictures that may lie between two"""
    n, at = len(x), np.asarray(at, float)
    a = np.floor(at).astype(int)
    f = (at - a).reshape(-1, *[1] * (x.ndim - 1))
    if loop:
        return x[a % n] * (1 - f) + x[(a + 1) % n] * f
    a = np.clip(a, 0, n - 1)
    return x[a] * (1 - f) + x[np.minimum(a + 1, n - 1)] * f
