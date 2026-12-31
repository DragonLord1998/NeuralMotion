// The demo in a real browser: node tests/demo.mjs [phone,sideways,tablet,desk] [folder for pictures]; NeuralShaders and NeuralCharacterEngine beside this folder
import { visit } from '../../NeuralShaders/show/visit.mjs';

await visit('NeuralMotion', (process.argv[2] || 'phone,desk').split(','), async (page, check) => {
  const press = (name) => page.locator('#deck button:visible', { hasText: new RegExp(`^${name}$`) }).first().click();
  await press('Moving');
  await press('Walk');
  const began = await page.waitForFunction(() => demo.now.m.name === 'walk' && demo.rig.where('hips')).then((h) => h.jsonValue());
  await page.waitForTimeout(2500);
  const [far, slides] = await page.evaluate(async () => {
    const at = demo.rig.where('hips')[2];
    // the foot that carries stays where it is
    demo.running(false);
    const { m } = demo.now,
      [from, to] = m.about.feet.l.find(([a, b, kind]) => kind === 'flat'),
      place = (k) => (demo.rig.bones(m.at(k / m.fps, { ahead: demo.rig.stride(m) })), demo.rig.where('foot_l')),
      a = place(from + 1),
      b = place(to - 1);
    return [at, Math.hypot(a[0] - b[0], a[2] - b[2])];
  });
  check('whoever walks gets ahead', far - began[2] > 1, `${(far - began[2]).toFixed(2)} m`);
  check('the foot that carries stays where it is', slides < 0.02, `${(1000 * slides).toFixed(1)} mm`);
  await press('Active');
  await press('Dance from a video');
  await page.waitForFunction(() => demo.now.m.name === 'dance_video');
  check('the dance from a video is the one made for Alex, half a minute long', await page.evaluate(() => demo.now.m.mine && Math.abs(demo.now.m.long - 30) < 0.1));
  await press('Sitting');
  await press('Sit on a chair');
  await page.waitForFunction(() => demo.now.m.name === 'chair_sit');
  check('there is something to sit on', (await page.evaluate(() => demo.show.stage.many)) === 1);
  await press('Sam');
  await page.waitForFunction(() => demo.rig.tall < 0.95, null, { timeout: 30000 });
  await page.evaluate(() => demo.choose('dance_video'));
  check('and Sam dances as made for Sam', await page.evaluate(() => demo.now.m.name === 'dance_video' && !demo.now.m.mine));
  await page.evaluate(() => demo.choose('chair_sit'));
  check('Sam can do the same', await page.evaluate(() => demo.now.m.name === 'chair_sit'));
  await page.evaluate(() => (demo.running(false), demo.seek(5)));
  await page.waitForTimeout(400);
  const seat = await page.evaluate(() => demo.rig.where('hips')[1]);
  check('and sits', seat > 0.4 && seat < 0.65, `${seat.toFixed(2)} m`);
}, process.argv[3]);
