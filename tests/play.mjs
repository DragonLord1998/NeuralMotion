// js/play.js against NeuralCharacterEngine in Python: the bones of a few movements at a few moments, for both free characters.
//   python tests/play.py | node tests/play.mjs      (NeuralCharacterEngine and NeuralShaders beside this folder)
import { readFileSync } from 'node:fs';
import { Rig, mixed, readMovement } from '../js/play.js';
import { readCharacter } from '../../NeuralShaders/src/glb.js';

const all = JSON.parse(readFileSync(0, 'utf8'));
let bad = 0;
const check = (name, ok, more) => (console.log(`${ok ? 'ok ' : 'NOT'} ${name}  ${more}`), (bad += !ok));
for (const [who, { names, tall, height, moments }] of Object.entries(all)) {
  const file = readFileSync(new URL(`../../NeuralCharacterEngine/examples/${who}.glb`, import.meta.url)),
    mesh = readCharacter(file.buffer.slice(file.byteOffset, file.byteOffset + file.length)),
    rig = new Rig(mesh);
  check(`${who}: as tall as in Python`, Math.abs(rig.tall - tall) < 2e-4 && Math.abs(rig.height - height) < 2e-4, `${rig.tall.toFixed(4)} and ${rig.height.toFixed(4)} m`);
  for (const { name, seconds, bones } of moments) {
    const m = readMovement(readFileSync(new URL(`../motions/${name}.motion.json`, import.meta.url), 'utf8')),
      own = rig.bones(m.at(seconds));
    // how far apart a point near each bone lies
    let far = 0;
    names.forEach((bone, i) => {
      const j = mesh.joints.indexOf(bone),
        p = [0, 1, 2].map((r) => mesh.places[3 * j + r] + 0.05);
      far = Math.max(far, Math.hypot(...[0, 1, 2].map((r) => [0, 1, 2, 3].reduce((s, c) => s + (own[12 * j + 4 * r + c] - bones[12 * i + 4 * r + c]) * (c < 3 ? p[c] : 1), 0))));
    });
    check(`${who}: ${name} at ${seconds} s`, far < 5e-4, `${(far * 1000).toFixed(3)} mm`);
  }
  const a = readMovement(readFileSync(new URL('../motions/walk.motion.json', import.meta.url), 'utf8')),
    b = readMovement(readFileSync(new URL('../motions/wave.motion.json', import.meta.url), 'utf8')),
    half = rig.bones(mixed(a.at(0.3), b.at(1), 0.5));
  check(`${who}: half way from one movement into another`, half.every(Number.isFinite), '');
  for (const name of ['walk', 'walk_brisk', 'walk_slow']) {
    const m = readMovement(readFileSync(new URL(`../motions/${name}.motion.json`, import.meta.url), 'utf8')),
      ahead = rig.stride(m),
      [from, to] = m.about.feet.l.find((q) => q[2] === 'flat'),
      seen = Array.from({ length: to - from + 1 }, (_, k) => (rig.bones(m.at((from + k) / m.fps, { ahead })), rig.where('toes_l')[2])),
      slides = Math.max(...seen) - Math.min(...seen);
    check(`${who}: ${name}, the foot that carries stays where it is`, slides < 0.012, `${(1000 * slides).toFixed(1)} mm; ${(ahead[1] * rig.tall).toFixed(2)} m a round, ${(m.travel[1] * rig.tall).toFixed(2)} as the file says`);
  }
  const on = a.at(10 * a.long, { ahead: true }).hips[2] - a.at(0).hips[2];
  check(`${who}: ten rounds of walking lead ahead`, Math.abs(on - 10 * a.travel[1]) < 1e-3, `${(on * rig.tall).toFixed(2)} m`);
}
console.log(bad ? `${bad} wrong` : 'all right');
process.exit(bad ? 1 : 0);
