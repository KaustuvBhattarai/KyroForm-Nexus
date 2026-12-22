import { superpose } from './superpose.js';
const rnd = (s => () => (s = s * 16807 % 2147483647) / 2147483647)(42);
const pts = Array.from({length: 120}, () => [rnd()*40-20, rnd()*40-20, rnd()*40-20]);

// known rotation (30 deg about x, 45 about z) + translation
const rx = Math.PI/6, rz = Math.PI/4;
const rot = p => {
  let [x,y,z] = p;
  [y,z] = [y*Math.cos(rx)-z*Math.sin(rx), y*Math.sin(rx)+z*Math.cos(rx)];
  [x,y] = [x*Math.cos(rz)-y*Math.sin(rz), x*Math.sin(rz)+y*Math.cos(rz)];
  return [x+7.5, y-3.25, z+11];
};
const ref = pts.map(rot);

// 1. exact recovery
let r = superpose(pts, ref);
console.log('exact   rmsd =', r.rmsd.toExponential(3), r.rmsd < 1e-9 ? 'PASS' : 'FAIL');

// 2. with noise, rmsd must approach the noise scale, not zero
const noisy = ref.map(p => p.map(v => v + (rnd()-0.5)*0.4));
r = superpose(pts, noisy);
const ok2 = r.rmsd > 0.05 && r.rmsd < 0.3;
console.log('noisy   rmsd =', r.rmsd.toFixed(4), ok2 ? 'PASS' : 'FAIL');

// 3. must NOT fit a reflection: mirror the reference, rmsd must stay large
const mirrored = ref.map(([x,y,z]) => [-x,y,z]);
r = superpose(pts, mirrored);
const ok3 = r.rmsd > 1;
console.log('mirror  rmsd =', r.rmsd.toFixed(3), ok3 ? 'PASS (no reflection fitted)' : 'FAIL');

// 4. applying the transform reproduces the reference
r = superpose(pts, ref);
const moved = r.apply(pts);
const maxd = Math.max(...moved.map((p,i) => Math.hypot(...p.map((v,j)=>v-ref[i][j]))));
console.log('apply   max deviation =', maxd.toExponential(3), maxd < 1e-8 ? 'PASS' : 'FAIL');
