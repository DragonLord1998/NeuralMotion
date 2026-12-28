"""How far the joints of a person go. Every joint is taken apart into a turn of the bone round itself and a swing of the bone, and
each is kept in its range. The figures are the usual ranges of anatomy books for adults, a little wider: movements are not measured
at a doctor's."""

import numpy as np
from scipy.spatial.transform import Rotation

from .body import SIDES, Body
from .plain import RANGE, D, table
from .turns import back, quats, soft, turned, vectors


def apart(own, axis):
    """angles of a joint: swing on the two axes across the bone, and the turn round the bone on the third"""
    if not axis.any():
        x, z, y = np.moveaxis(Rotation.from_matrix(own.reshape(-1, 3, 3)).as_euler("XZY"), 1, 0)
        return np.stack((x, y, z), 1).reshape(*own.shape[:-2], 3)
    q = quats(own)
    along = q[..., :3] @ axis
    n = np.sqrt(along**2 + q[..., 3] ** 2)
    ok = n > 1e-6
    t = np.where(ok, 2 * np.arctan2(along, q[..., 3]), 0.0)
    t = (t + np.pi) % (2 * np.pi) - np.pi
    swing = vectors(own @ back(turned(t[..., None] * axis)))
    return swing + t[..., None] * axis


def together(angles, axis):
    if not axis.any():
        return Rotation.from_euler("XZY", angles.reshape(-1, 3)[:, [0, 2, 1]]).as_matrix().reshape(*angles.shape[:-1], 3, 3)
    t = angles @ axis
    return turned(angles - t[..., None] * axis) @ turned(t[..., None] * axis)


def joints(body):
    """every role with a range that this character has, and the bone with a role above it"""
    named = set(body.roles.values())
    for r in RANGE:
        for role in (r,) if r in body.roles else [f"{r}_{s}" for s in SIDES if f"{r}_{s}" in body.roles]:
            up = body.above(body.parent[body.roles[role]], named)
            if up >= 0:
                yield role, body.roles[role], up


def angles(body, R):
    """{role: n x 3 angles}"""
    return {role: apart(own(body, R, j, up), table(role)[0]) for role, j, up in joints(body)}


def own(body, R, j, up):
    """the turn of a bone against the one above it. A foot is at zero when it is flat on the floor, whatever it looks like in the file"""
    return back(R[:, up] @ body.rest(up).T) @ R[:, j] @ body.rest(j).T


def over(motion, character):
    """by how many degrees every joint goes beyond its range at worst; only those that do"""
    body = character if isinstance(character, Body) else Body(character)
    R, _ = body.open(motion)
    out = {}
    for role, a in angles(body, R).items():
        _, low, high = table(role)
        far = np.maximum(np.maximum(low - a, a - high), 0).max() / D
        if far > 0.05:
            out[role] = float(far)
    return out


def limit(body, R, loop=False):
    """the same turns with every joint in its range. Hands and feet may move by this: put them right afterwards"""
    R = R.copy()
    for role, j, up in joints(body):
        axis, low, high = table(role)
        a = apart(own(body, R, j, up), axis)
        off = np.clip(a, low, high) - a
        if not off.any():
            continue
        # taken back a little before and after, so that the joint does not stop dead
        eased = soft(off, 1.5, loop)
        new = np.clip(a + np.where(np.abs(eased) > np.abs(off), eased, off), np.minimum(low, a), np.maximum(high, a))
        new = np.clip(new, low, high)
        body.turn(R, j, R[:, up] @ body.rest(up).T @ together(new, axis) @ body.rest(j) @ back(R[:, j]))
    return R
