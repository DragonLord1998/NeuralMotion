// A .motion.json on a character, in a page, without Python: the same as `Motion.on` and `Character.matrices` of NeuralCharacterEngine.
//
//   import { Rig, readMovement } from 'https://dragonlord1998.github.io/NeuralMotion/js/play.js';
//   const rig = new Rig(mesh);                       // what `loadCharacter` of NeuralShaders gives, or the same fields from elsewhere, see below
//   const walk = readMovement(await (await fetch('…/motions/walk.motion.json')).json());
//   const ahead = rig.stride(walk);                  // how far this body gets with each round; leave it out, and they walk on the spot
//   character.pose(rig.bones(walk.at(seconds, { ahead })));     // 12 numbers for each bone, rows of 3 x 4: from the file into the room
//   rig.bones(mixed(a.at(1.2), b.at(0), 0.3));       // on the way from one movement into another
//
// mesh        joints: names of the bones; places: where each begins, 3 numbers; up: the bone each one hangs on, or -1; points, bones, weights: of the
//             skin, four bones for each point; extras.neural_character.roles: { role: name of a bone }. Metres, the face towards +z, as Alex and Sam

const X = [1, 0, 0],
  Y = [0, 1, 0],
  Z = [0, 0, 1],
  ONE = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const less = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const times = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const length = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => times(a, 1 / Math.max(length(a), 1e-12));
const chain = (a, b) => {
  const o = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
  return o;
};
const by = (m, v) => [dot(m, v), m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]];
const back = (m) => [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
// a turn whose first column lies along `main`, and the second as near to `second` as it can
function frame(main, second) {
  const x = unit(main),
    y = unit(less(second, times(x, dot(second, x)))),
    z = cross(x, y);
  return [x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]];
}
// the shortest turn from one way to another
function arc(from, to) {
  const a = unit(from),
    b = unit(to),
    c = dot(a, b),
    v = cross(a, b);
  if (c < -0.999999) {
    const w = unit(cross(a, Math.abs(a[0]) < 0.9 ? X : Y));
    return ONE.map((o, i) => 2 * w[(i / 3) | 0] * w[i % 3] - o);
  }
  const k = 1 / (1 + c);
  return [
    c + k * v[0] * v[0], k * v[0] * v[1] - v[2], k * v[0] * v[2] + v[1],
    k * v[0] * v[1] + v[2], c + k * v[1] * v[1], k * v[1] * v[2] - v[0],
    k * v[0] * v[2] - v[1], k * v[1] * v[2] + v[0], c + k * v[2] * v[2],
  ]; // prettier-ignore
}
function turnOf(x, y, z, w) {
  const n = 1 / Math.hypot(x, y, z, w);
  ((x *= n), (y *= n), (z *= n), (w *= n));
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
    2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
  ]; // prettier-ignore
}
const FINGERS = ['thumb', 'index', 'middle', 'ring', 'little'];

// ---- a movement ----
const unpack = (text, Kind) => {
  const raw = atob(text),
    bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Kind(bytes.buffer);
};
export class Movement {
  constructor(file) {
    if (file.neural_motion !== 1) throw Error('this is no .motion.json of version 1');
    const { name, fps, loop, frames, bones, parts = {}, about = {} } = file;
    Object.assign(this, { name, fps, loop, frames, roles: bones, parts, about, label: about.label || name });
    this.turns = unpack(file.turns, Int16Array);
    this.hips = unpack(file.hips, Float32Array);
    this.long = loop ? frames / fps : (frames - 1) / fps; // seconds
    /** a round of walking stays on the spot; this is how far somebody would get in one round: to the left and ahead, in heights of the hips */
    this.travel = about.travel || [0, 0];
  }

  /** seconds -> a pose: { roles, turns: 4 numbers for each role, hips: 3 numbers }. What goes in a round goes on for ever. ahead: true, and whoever
   *  walks gets ahead instead of staying on the spot; or what `rig.stride` gives, so that no foot slides under legs of another length */
  at(seconds, { ahead = false } = {}) {
    const n = this.frames,
      wide = 4 * this.roles.length,
      s = this.loop ? (((seconds * this.fps) % n) + n) % n : Math.max(0, Math.min(seconds * this.fps, n - 1)),
      a = Math.floor(s) % n,
      b = this.loop ? (a + 1) % n : Math.min(a + 1, n - 1),
      f = s - Math.floor(s),
      turns = new Float32Array(wide);
    for (let k = 0; k < wide; k += 4) blend(turns, k, this.turns, a * wide + k, this.turns, b * wide + k, f);
    const hips = [0, 1, 2].map((i) => this.hips[3 * a + i] * (1 - f) + this.hips[3 * b + i] * f);
    if (ahead) {
      const [left, on] = ahead === true ? this.travel : ahead;
      hips[0] += (seconds / this.long) * left;
      hips[2] += (seconds / this.long) * on;
    }
    return { roles: this.roles, turns, hips };
  }
}
export const readMovement = (file) => new Movement(typeof file === 'string' ? JSON.parse(file) : file);

function blend(out, o, a, i, b, j, f) {
  const la = Math.hypot(a[i], a[i + 1], a[i + 2], a[i + 3]) || 1,
    lb = Math.hypot(b[j], b[j + 1], b[j + 2], b[j + 3]) || 1;
  const same = a[i] * b[j] + a[i + 1] * b[j + 1] + a[i + 2] * b[j + 2] + a[i + 3] * b[j + 3] < 0 ? -1 : 1;
  let l = 0;
  for (let k = 0; k < 4; k++) l += (out[o + k] = (a[i + k] / la) * (1 - f) + ((same * b[j + k]) / lb) * f) ** 2;
  l = Math.sqrt(l) || 1;
  for (let k = 0; k < 4; k++) out[o + k] /= l;
}
/** two poses -> one between them, u from 0 to 1 */
export function mixed(a, b, u) {
  if (u <= 0) return a;
  if (u >= 1) return b;
  const turns = new Float32Array(b.turns.length);
  b.roles.forEach((role, k) => {
    const i = a.roles === b.roles ? k : a.roles.indexOf(role);
    if (i < 0) turns.set(b.turns.subarray(4 * k, 4 * k + 4), 4 * k);
    else blend(turns, 4 * k, a.turns, 4 * i, b.turns, 4 * k, u);
  });
  return { roles: b.roles, turns, hips: a.hips.map((v, i) => v + (b.hips[i] - v) * u) };
}

// ---- a character ----
export class Rig {
  constructor(mesh) {
    const given = mesh.extras?.neural_character?.roles || {},
      J = mesh.joints.length;
    this.mesh = mesh;
    this.up = mesh.up;
    this.roles = {};
    for (const role of new Set([...Object.keys(given), ...mesh.joints])) {
      const j = mesh.joints.indexOf(given[role] ?? role);
      if (j >= 0) this.roles[role] = j;
    }
    this.places = Array.from({ length: J }, (_, j) => [mesh.places[3 * j], mesh.places[3 * j + 1], mesh.places[3 * j + 2]]);
    this.order = []; // every bone after the one it hangs on
    const add = (j) => {
      if (this.order.includes(j)) return;
      if (this.up[j] >= 0) add(this.up[j]);
      this.order.push(j);
    };
    for (let j = 0; j < J; j++) add(j);
    this.upright();
  }

  // the pose that every movement counts from: upright, the arms level to the sides, thumbs ahead, whatever pose the file was made in
  upright() {
    const { roles: r, places: P } = this,
      own = new Map(),
      to = (a, b) => less(P[r[b]], P[r[a]]);
    for (const [s, way] of [['l', X], ['r', times(X, -1)]]) {
      const upper = to(`upper_arm_${s}`, `forearm_${s}`),
        fore = to(`forearm_${s}`, `hand_${s}`),
        hinge = cross(upper, fore);
      if (length(hinge) > 0.12 * length(upper) * length(fore)) {
        const level = frame(way, cross(way, Z)); // the elbow is bent: it shows how the arm is turned
        own.set(r[`upper_arm_${s}`], chain(level, back(frame(upper, hinge))));
        own.set(r[`forearm_${s}`], chain(level, back(frame(fore, hinge))));
      } else {
        own.set(r[`upper_arm_${s}`], arc(upper, way));
        own.set(r[`forearm_${s}`], arc(fore, way));
      }
      const f = Object.fromEntries(FINGERS.filter((k) => `${k}_1_${s}` in r).map((k) => [k, P[r[`${k}_1_${s}`]]]));
      if (f.middle && f.index && (f.little || f.ring))
        own.set(r[`hand_${s}`], chain(frame(way, Z), back(frame(less(f.middle, P[r[`hand_${s}`]]), less(f.index, f.little || f.ring)))));
      own.set(r[`thigh_${s}`], arc(to(`thigh_${s}`, `shin_${s}`), times(Y, -1)));
      own.set(r[`shin_${s}`], arc(to(`shin_${s}`, `foot_${s}`), times(Y, -1)));
      const toes = this.ahead(s);
      own.set(r[`foot_${s}`], arc([toes[0], 0, toes[2]], Z));
    }
    this.made = [];
    for (const j of this.order) this.made[j] = own.get(j) || (this.up[j] >= 0 ? this.made[this.up[j]] : ONE);
    for (const s of 'lr') if (`collar_${s}` in r) this.made[r[`collar_${s}`]] = ONE;
    this.joints = [];
    for (const j of this.order) {
      const p = this.up[j];
      this.joints[j] = p < 0 ? P[j] : less(this.joints[p], times(by(this.made[p], less(P[j], P[p])), -1));
    }
    const { points, bones, weights } = this.mesh,
      move = this.joints.map((v, j) => less(v, by(this.made[j], P[j])));
    let low = Infinity,
      top = -Infinity;
    for (let i = 0; i < points.length / 3; i++) {
      let y = 0,
        all = 0;
      for (let k = 4 * i; k < 4 * i + 4; k++) {
        const w = weights[k],
          m = this.made[bones[k]];
        if (!w) continue;
        y += w * (m[3] * points[3 * i] + m[4] * points[3 * i + 1] + m[5] * points[3 * i + 2] + move[bones[k]][1]);
        all += w;
      }
      low = Math.min(low, y / all);
      top = Math.max(top, y / all);
    }
    for (const v of (this.joints = this.joints.map((v) => [...v]))) v[1] -= low;
    this.height = top - low;
    this.tall = this.joints[r.hips][1]; // how high the hips are: movements are measured in this
  }

  // where a foot points: to its toes, or to the point of it that is furthest from the ankle
  ahead(s) {
    const { roles: r, places: P, mesh } = this,
      foot = r[`foot_${s}`];
    if (`toes_${s}` in r) return less(P[r[`toes_${s}`]], P[foot]);
    let best = Z,
      far = 0;
    for (let i = 0; i < mesh.points.length / 3; i++) {
      let k = 4 * i;
      for (let q = k + 1; q < 4 * i + 4; q++) if (mesh.weights[q] > mesh.weights[k]) k = q;
      const v = less([mesh.points[3 * i], mesh.points[3 * i + 1], mesh.points[3 * i + 2]], P[foot]);
      if (mesh.bones[k] === foot && Math.hypot(v[0], v[2]) > far) [best, far] = [v, Math.hypot(v[0], v[2])];
    }
    return best;
  }

  /** a pose -> 12 numbers for each bone. Afterwards `where(role)` says where a bone begins, in the room */
  bones(pose) {
    const { roles, up, joints, places, made, order } = this,
      own = new Map(pose.roles.map((role, k) => [roles[role], 4 * k])),
      q = pose.turns,
      R = [],
      at = [],
      out = new Float32Array(12 * order.length);
    for (const j of order) {
      const p = up[j],
        k = own.get(j);
      R[j] = k === undefined ? (p < 0 ? ONE : R[p]) : turnOf(q[k], q[k + 1], q[k + 2], q[k + 3]);
      at[j] = p < 0 ? [...joints[j]] : less(at[p], times(by(R[p], less(joints[j], joints[p])), -1));
    }
    const move = pose.hips.map((v, i) => v * this.tall - at[roles.hips][i]);
    for (const j of order) {
      for (let i = 0; i < 3; i++) at[j][i] += move[i];
      const m = chain(R[j], made[j]),
        o = by(m, places[j]);
      for (let i = 0; i < 3; i++) out.set([m[3 * i], m[3 * i + 1], m[3 * i + 2], at[j][i] - o[i]], 12 * j + 4 * i);
    }
    this.now = at;
    return out;
  }

  /** how far this body gets in one round of a movement that walks, as `travel`: told by the feet, which stay where they carry */
  stride(movement) {
    const { about, frames, fps, travel } = movement,
      way = [0, 0];
    let many = 0;
    if (!travel[0] && !travel[1]) return travel;
    for (const s of 'lr')
      for (const [from, to, kind] of about.feet?.[s] || []) {
        if (kind !== 'flat' || to - from < 3) continue;
        const [a, b] = [from, to].map((k) => (this.bones(movement.at(k / fps)), ['foot', 'toes'].map((r) => this.where(`${r}_${s}`) || this.where(`foot_${s}`))));
        for (const k of [0, 2]) way[k / 2] += (a[0][k] + a[1][k] - b[0][k] - b[1][k]) / 2 / this.tall;
        many += (to - from) / frames;
      }
    return many ? way.map((v) => v / many) : travel;
  }

  where(role) {
    return this.now[this.roles[role]];
  }
}
