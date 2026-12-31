// The demo: ready movements on Alex and Sam. The stage and the drawing come from NeuralShaders, the characters from NeuralCharacterEngine; both have
// to stand beside this folder, as they do online.
import { chips, createShow, el, segment, slider } from '../../NeuralShaders/show/show.js';
import { Rig, mixed, readMovement } from '../js/play.js';

const MADE = 0.8793, // metres from the floor to the hips of the character the ready movements were made with
  BLEND = 0.45, // seconds from one movement into the next
  REST = 0.7; // seconds before one that has an end begins again
const GROUPS = {
  going: ['Moving', 'walk walk_brisk walk_slow jog jump jump_joy wave bow clap shrug nod head_shake pose_hip idle_calm idle_look idle_weight'],
  sport: ['Active', 'dance_video dance_groove dance_easy jumping_jack exercise_jog exercise_lunge squat yoga_tree yoga_warrior stretch stretch_down breathe'],
  seats: ['Sitting', 'chair_sit sofa_sit sofa_lie sofa_laugh floor_sit floor_calm desk_think edge_sit'],
  home: ['At home', 'drink eat_apple hair_brush teeth_brush broom_sweep mop_floor vacuum_clean clothes_fold jacket_on carry fan_self mirror_look'],
};
const FIRST = 'dance_groove';

const show = await createShow({ name: 'NeuralMotion', what: '128 ready movements, and a dance captured from a video' });
if (show) start().catch((e) => (console.error(e), show.say('Something is missing', e.message)));

async function start() {
  const get = async (name, folder = '../motions') => {
    const r = await fetch(new URL(`${folder}/${name}`, import.meta.url));
    if (!r.ok) throw Error(`${name} could not be loaded`);
    return r.json();
  };
  // the ready movements were made for Sam. Where they do not fit Alex there is one made for Alex, see make.py
  const [{ ready }, own, captured] = await Promise.all([get('index.json'), get('index.json', 'alex'), get('index.json', '../captured')]),
    files = new Map(),
    movement = async (name) => {
      const alex = whose === 'alex' && (own.includes(name) || captured.alex.includes(name)),
        file = captured.ready[name] ? [`${name}${alex ? '.alex' : ''}.motion.json`, '../captured'] : [`${name}.motion.json`, alex ? 'alex' : undefined],
        key = file.join();
      if (!files.has(key)) files.set(key, Object.assign(readMovement(await get(...file)), { mine: alex }));
      return files.get(key);
    },
    people = new Map();
  Object.assign(ready, captured.ready);
  let who = null, // { rig, drawing }
    whose = 'alex',
    now = null, // { m, t, at: where on the floor, in heights of the hips }
    from = null, // what was shown before, while one goes over into the other
    u = 1,
    rest = 0,
    plays = true,
    pace = 1,
    group = 'sport',
    asked = 0;

  const person = async (name) => {
    if (!people.has(name)) {
      const { mesh, drawing } = await show.character(name);
      people.set(name, { rig: new Rig(mesh), drawing });
    }
    whose = name;
    if (now) {
      // the same moment of the same movement, as it is for this body
      let m;
      do m = await movement(now.m.name);
      while (m.name !== now.m.name);
      if (whose !== name) return;
      [now, from] = [{ ...now, m }, null];
    }
    who = people.get(name);
    seat();
  };
  const strides = new Map(), // how far each of them gets with each movement
    stride = (m) => {
      const key = `${who.rig.tall} ${m.name}`;
      if (!strides.has(key)) strides.set(key, who.rig.stride(m));
      return strides.get(key);
    };
  const poseOf = ({ m, t, at }) => {
    const p = m.at(t, { ahead: stride(m) });
    p.hips[0] += at[0];
    p.hips[2] += at[1];
    return p;
  };
  // a plain block where the movement needs something to sit or lie on
  const seat = () => {
    const s = now?.m.about.seat;
    if (!who || !s || s[1] < 0.05) return show.stage.blocks([]);
    const k = now.m.mine ? 1 : who.rig.tall / MADE,
      [x, y, z] = s.map((v) => v * k),
      [a, b] = now.at.map((v) => v * who.rig.tall),
      [l, r, back, ahead] = now.m.about.lie ? [1.15, 0.95, 0.42, 0.26] : [0.27, 0.27, 0.28, 0.18];
    show.stage.blocks([[a + x + (r - l) / 2, y / 2, b + z + (ahead - back) / 2, l + r, y, back + ahead, 0]]);
  };

  // ---- the panel ----
  const title = el('h2'),
    about = el('p'),
    icon = (go) => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${go ? 'M6 4h4.500v16H6zM13.500 4H18v16h-4.500z' : 'M7 3.500 20 12 7 20.500z'}"/></svg>`,
    play = el('button', { innerHTML: icon(true), ariaLabel: 'Pause' }),
    feet = { l: el('div', { className: 'feet' }), r: el('div', { className: 'feet' }) },
    scrub = el('input', { type: 'range', min: 0, max: 1, step: 0.001, value: 0, ariaLabel: 'Place in the movement' }),
    place = el('div', { className: 'place' }, scrub),
    time = el('div', { className: 'time' }, el('span', { textContent: 'Left' }), feet.l, el('span', { textContent: 'Right' }), feet.r, place),
    words = (key) => GROUPS[key][1].split(' ').filter((n) => ready[n]).map((n) => [n, ready[n].label]),
    list = chips(words(group), FIRST, (name) => choose(name), 'Movements'),
    groups = segment(Object.entries(GROUPS).map(([k, [name]]) => [k, name]), group, (k) => ((group = k), list.fill(words(k)), list.set(now.m.name), note()), 'Kind of movement');
  list.classList.add('list');
  const running = (yes) => {
    plays = yes;
    play.innerHTML = icon(yes);
    play.ariaLabel = yes ? 'Pause' : 'Play';
  };
  play.onclick = () => {
    if (!plays && !now.m.loop && now.t >= now.m.long) now.t = 0;
    running(!plays);
  };
  scrub.oninput = () => {
    running(false);
    now.t = Math.floor(now.t / now.m.long) * (now.m.loop ? now.m.long : 0) + scrub.value * now.m.long * 0.9999;
    u = 1;
  };
  const note = () => {
    const { m } = now;
    title.textContent = m.label;
    about.textContent = `${m.long.toFixed(1)} s, ${m.loop ? 'goes round and round' : 'has an end'}${group === 'home' ? '. What the hands hold is not drawn here' : ''}`;
    for (const s of 'lr')
      feet[s].replaceChildren(
        ...(m.about.feet?.[s] || []).flatMap(([a, b, kind]) =>
          // a step may go over the end of a round
          [0, -m.frames].map((k) => [Math.max(0, a + k), Math.min(m.frames, b + k)]).filter(([a, b]) => b > a).map(([a, b]) => {
            const e = el('i', { className: kind, title: kind === 'flat' ? 'the whole sole' : `on the ${kind}` });
            e.style.left = `${(100 * a) / m.frames}%`;
            e.style.width = `${(100 * (b - a)) / m.frames}%`;
            return e;
          }),
        ),
      );
  };
  async function choose(name) {
    const mine = ++asked,
      m = await movement(name);
    if (mine !== asked) return;
    const start = m.at(0).hips;
    if (now) {
      from = now;
      const { hips } = poseOf(now);
      now = { m, t: 0, at: [hips[0] - start[0], hips[2] - start[2]] };
      u = 0;
    } else now = { m, t: 0, at: [-start[0], -start[2]] };
    rest = 0;
    running(true);
    seat();
    note();
    list.set(name);
  }

  await Promise.all([person('alex'), choose(FIRST)]);
  seat();
  show.panel(
    el('div', { className: 'now' }, el('div', {}, title, about), play),
    time,
    groups,
    list,
    el(
      'div',
      { className: 'who' },
      segment([['alex', 'Alex'], ['sam', 'Sam']], 'alex', person, 'Character'),
      slider({ label: 'Speed', min: 0.25, max: 1.5, step: 0.05, value: 1, text: (v) => `${v.toFixed(2)} ×`, on: (v) => (pace = v) }),
    ),
  );
  list.set(FIRST);

  show.run((dt) => {
    if (plays) {
      if (!now.m.loop && now.t >= now.m.long) {
        if ((rest += dt) > REST) {
          from = { ...now };
          now.t = u = rest = 0;
        }
      } else now.t += dt * pace;
    }
    u = Math.min(1, u + dt / BLEND);
    const w = u * u * (3 - 2 * u),
      pose = w < 1 && from ? mixed(poseOf(from), poseOf(now), w) : poseOf(now),
      { rig, drawing } = who;
    drawing.pose(rig.bones(pose));
    drawing.eyes({ blink: true });
    const part = now.m.loop ? (now.t / now.m.long) % 1 : Math.min(1, now.t / now.m.long);
    place.style.setProperty('--at', part);
    if (plays) scrub.value = part;
    const [head, l, r] = ['head', 'foot_l', 'foot_r'].map((role) => rig.where(role)),
      middle = [0, 2].map((k) => (2 * head[k] + l[k] + r[k]) / 4), // whoever sits has the feet ahead, whoever lies has them far away
      wide = Math.hypot(...[0, 2].map((k) => head[k] - (l[k] + r[k]) / 2)) / 2 + 0.3;
    return { things: [drawing], tall: rig.height, middle, wide, places: ['head', 'hand_l', 'hand_r', 'foot_l', 'foot_r'].map((r) => rig.where(r)) };
  });
  globalThis.demo = { show, choose, person, get now() { return now; }, get rig() { return who.rig; }, running, seek: (t) => ((now.t = t), (u = 1)) }; // for tests
}
