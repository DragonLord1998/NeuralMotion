"""Turns, limbs and the range of joints with NumPy alone, for what also has to run in a page (fit.py), where SciPy would be 14 MB."""

import numpy as np

SIDES = ("l", "r")
WAY = {"l": 1.0, "r": -1.0}  # the left side of a character is at +x
X, Y, Z = np.eye(3)
D = np.pi / 180
HIP = np.zeros(3)  # taken apart in the order of the anatomy books: forwards, sideways, round itself

# role: the axis of the bone, then for x, y, z the lowest and the highest angle in degrees. On the axis of the bone it is the turn round
# itself, on the others the swing. For the left side; the right one is its mirror picture. x: forwards, y: to the left, z: to the right
RANGE = {
    "spine": (Y, (-30, 50), (-25, 25), (-25, 25)),
    "chest": (Y, (-30, 55), (-40, 40), (-30, 30)),
    "neck": (Y, (-35, 45), (-45, 45), (-30, 30)),
    "head": (Y, (-40, 45), (-60, 60), (-35, 35)),
    "collar": (X, (-20, 20), (-35, 25), (-20, 45)),
    "upper_arm": (X, (-110, 110), (-140, 65), (-125, 100)),
    "forearm": (X, (-100, 100), (-155, 4), (-12, 12)),
    "hand": (X, (-60, 60), (-30, 40), (-85, 75)),
    "thigh": (HIP, (-140, 35), (-50, 65), (-35, 65)),
    "shin": (-Y, (-4, 158), (-25, 25), (-10, 10)),
    "foot": (-Y, (-35, 60), (-35, 35), (-25, 25)),
    "toes": (Z, (-70, 45), (-15, 15), (-15, 15)),
}


def table(role):
    """the bone's axis and its range in radians, for either side"""
    side = role[-1] if role[-2:] in ("_l", "_r") else ""
    axis, *lims = RANGE[role[:-2] if side else role]
    low, high = (np.array(v, float) * D for v in zip(*lims))
    if side == "r":  # seen in a mirror, turns round y and z go the other way
        axis = axis * [-1, 1, 1]
        low, high = np.array([low[0], -high[1], -high[2]]), np.array([high[0], -low[1], -low[2]])
    return axis, low, high


# ---- directions and turns ----
def unit(v):
    return v / np.maximum(np.sqrt((v * v).sum(-1, keepdims=True)), 1e-12)


def dot(a, b):
    return (a * b).sum(-1, keepdims=True)


def by(R, v):
    """turned places: R n x 3 x 3, v n x 3 or one place"""
    return (R @ (v[..., None] if v.ndim > 1 else v[:, None]))[..., 0]


def back(R):
    return np.swapaxes(R, -1, -2)


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * t * (10 + t * (6 * t - 15))


def turned(v):
    """matrices of rotation vectors"""
    a = np.sqrt((v * v).sum(-1))
    s, c = np.sinc(a / np.pi), 0.5 * np.sinc(a / 2 / np.pi) ** 2
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    M = c[..., None, None] * v[..., None] * v[..., None, :]
    k = np.cos(a)
    M[..., 0, 0] += k
    M[..., 1, 1] += k
    M[..., 2, 2] += k
    for i, j, w in ((2, 1, x), (0, 2, y), (1, 0, z)):
        M[..., i, j] += s * w
        M[..., j, i] -= s * w
    return M


def quats(R):
    """x, y, z, w of matrices"""
    m = R.reshape(-1, 3, 3)
    a, b, c = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    t = a + b + c
    xy, xz, yz = m[:, 1, 0] + m[:, 0, 1], m[:, 2, 0] + m[:, 0, 2], m[:, 2, 1] + m[:, 1, 2]
    wx, wy, wz = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]
    # four ways to work it out; the one with the largest number on the diagonal is exact
    ways = np.stack(
        [np.stack(w, 1) for w in ((1 - t + 2 * a, xy, xz, wx), (xy, 1 - t + 2 * b, yz, wy), (xz, yz, 1 - t + 2 * c, wz), (wx, wy, wz, 1 + t))]
    )
    return unit(ways[np.stack((a, b, c, t)).argmax(0), np.arange(len(m))]).reshape(*R.shape[:-2], 4)


def vectors(R):
    """rotation vectors of matrices, the short way round"""
    q = quats(R)
    q = q * np.where(q[..., 3:] < 0, -1, 1)
    s = np.sqrt((q[..., :3] ** 2).sum(-1, keepdims=True))
    return q[..., :3] * np.where(s > 1e-6, 2 * np.arctan2(s, q[..., 3:]) / np.maximum(s, 1e-12), 2.0)


def arc(a, b):
    """the shortest turns from directions a to directions b"""
    a, b = unit(a), unit(b)
    v, c = np.cross(a, b), dot(a, b)[..., 0]
    K = np.zeros((*v.shape, 3))
    for i, j, k in ((2, 1, 0), (0, 2, 1), (1, 0, 2)):
        K[..., i, j], K[..., j, i] = v[..., k], -v[..., k]
    return np.eye(3) + K + K @ K * (1 / np.maximum(1 + c, 1e-3))[..., None, None]


def frame(way, pole):
    """axes along `way`, with the second one as near to `pole` as can be"""
    x = unit(way)
    y = unit(pole - x * dot(pole, x))
    return np.stack((x, y, np.cross(x, y)), -1)


# ---- joints ----
def angles(own, axis):
    """angles of a joint: swing on the two axes across the bone, and the turn round the bone on the third"""
    if not axis.any():  # x, then z, then y
        z = np.arcsin(np.clip(-own[:, 0, 1], -1, 1))
        return np.stack((np.arctan2(own[:, 2, 1], own[:, 1, 1]), np.arctan2(own[:, 0, 2], own[:, 0, 0]), z), 1)
    q = quats(own)
    along = q[:, :3] @ axis
    t = np.where(np.hypot(along, q[:, 3]) > 1e-6, 2 * np.arctan2(along, q[:, 3]), 0.0)
    t = ((t + np.pi) % (2 * np.pi) - np.pi)[:, None] * axis
    return vectors(own @ turned(-t)) + t


def beyond(own, role):
    """by how many radians a joint is beyond its range, for every picture"""
    axis, low, high = table(role)
    a = angles(own, axis)
    return np.maximum(np.maximum(low - a, a - high), 0).max(1)


def bend(S, goal, a, b, pole, most=0.9985):
    """two bones as long as a and b from S towards `goal`, their joint to the side of `pole`: the places of the joint and of the end"""
    d = goal - S
    u = unit(d)
    far = np.clip(np.sqrt((d * d).sum(-1)), abs(a - b) * 1.02 + 0.02 * (a + b), (a + b) * most)[:, None]
    x = (a * a - b * b + far * far) / (2 * far)
    y = np.sqrt(np.maximum(a * a - x * x, 0))
    return S + u * x + unit(pole - u * dot(pole, u)) * y, S + u * far


# ---- over time ----
def soft(x, wide, loop=False):
    """smoothed over some pictures; the ends stay, or go round"""
    if wide <= 0 or len(x) < 3:
        return x
    r = int(4 * wide + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / wide) ** 2)
    k /= k.sum()
    n = len(x)
    i = np.arange(-r, n + r)
    y = x[i % n if loop else np.clip(i, 0, n - 1)]
    return sum(w * y[j : j + n] for j, w in enumerate(k))


def widest(x, r, loop=False):
    """the largest number within r pictures"""
    n = len(x)
    i = np.arange(-r, n + r)
    y = x[i % n if loop else np.clip(i, 0, n - 1)]
    return np.max([y[j : j + n] for j in range(2 * r + 1)], 0)


def eased(v, loop=False, wide=0.8):
    """a push that begins before it is needed and ends after it, but is never weaker where it counts. v: n x k"""
    size = np.sqrt((v * v).sum(1))
    way = soft(v, wide, loop)
    long = np.sqrt((way * way).sum(1, keepdims=True))
    return soft(np.where(long > 1e-9, way / np.maximum(long, 1e-9), 0) * soft(widest(size, 1, loop), wide, loop)[:, None], 0.5, loop)


def fine(x, at, n, loop=False):
    """numbers known at the pictures `at`, for all n pictures, on a curve without corners"""
    x = np.asarray(x, float)
    if len(at) == n:
        return x
    t = np.arange(n)
    if loop:
        at, x = np.r_[at[-2:] - n, at, at[:2] + n], np.concatenate((x[-2:], x, x[:2]))
    k = np.clip(np.searchsorted(at, t, side="right") - 1, 0, len(at) - 2)
    slope = np.gradient(x, at, axis=0)
    h = (at[k + 1] - at[k]).astype(float)
    f = (t - at[k]) / h
    if x.ndim > 1:
        h, f = h[:, None], f[:, None]
    f2, f3 = f * f, f * f * f
    return x[k] * (2 * f3 - 3 * f2 + 1) + x[k + 1] * (3 * f2 - 2 * f3) + (slope[k] * (f3 - 2 * f2 + f) + slope[k + 1] * (f3 - f2)) * h
