/* Optimal rigid superposition of two equal-length point sets.
 *
 * Horn's quaternion method (J Opt Soc Am A 4:629, 1987): build the 4x4 symmetric
 * matrix from the cross-covariance, take its largest eigenvector, read the rotation
 * off that quaternion. Chosen over Kabsch/SVD because the largest eigenvector of a
 * small symmetric matrix needs only Jacobi rotations -- no SVD implementation, and
 * it cannot return a reflection, which the naive SVD form can.
 */

function centroid(p) {
  const c = [0, 0, 0];
  for (const v of p) { c[0] += v[0]; c[1] += v[1]; c[2] += v[2]; }
  return c.map(x => x / p.length);
}

/** Largest eigenpair of a real symmetric n x n matrix, by cyclic Jacobi. */
function jacobiTop(A, iters = 64) {
  const n = A.length;
  const a = A.map(r => r.slice());
  let V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < iters; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i][j] * a[i][j];
    if (off < 1e-20) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(a[p][q]) < 1e-18) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < n; k++) {
        const akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < n; k++) {
        const apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < n; k++) {
        const vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq;
      }
    }
  }
  let best = 0;
  for (let i = 1; i < n; i++) if (a[i][i] > a[best][best]) best = i;
  return { value: a[best][best], vector: V.map(r => r[best]) };
}

/**
 * @param {number[][]} mob  moving points
 * @param {number[][]} ref  reference points, same length
 * @returns {{apply:(p:number[][])=>number[][], rmsd:number, n:number}}
 */
export function superpose(mob, ref) {
  if (mob.length !== ref.length) throw new Error(`length mismatch ${mob.length} vs ${ref.length}`);
  if (mob.length < 3) throw new Error(`need >= 3 points, got ${mob.length}`);
  const cm = centroid(mob), cr = centroid(ref);
  const x = mob.map(v => [v[0] - cm[0], v[1] - cm[1], v[2] - cm[2]]);
  const y = ref.map(v => [v[0] - cr[0], v[1] - cr[1], v[2] - cr[2]]);

  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let k = 0; k < x.length; k++)
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) S[i][j] += x[k][i] * y[k][j];

  const [[Sxx, Sxy, Sxz], [Syx, Syy, Syz], [Szx, Szy, Szz]] = S;
  const N = [
    [Sxx + Syy + Szz, Syz - Szy,        Szx - Sxz,        Sxy - Syx],
    [Syz - Szy,       Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz],
    [Szx - Sxz,       Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy],
    [Sxy - Syx,       Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz],
  ];
  const [q0, q1, q2, q3] = jacobiTop(N).vector;
  const R = [
    [q0*q0+q1*q1-q2*q2-q3*q3, 2*(q1*q2-q0*q3),         2*(q1*q3+q0*q2)],
    [2*(q1*q2+q0*q3),         q0*q0-q1*q1+q2*q2-q3*q3, 2*(q2*q3-q0*q1)],
    [2*(q1*q3-q0*q2),         2*(q2*q3+q0*q1),         q0*q0-q1*q1-q2*q2+q3*q3],
  ];
  const apply = pts => pts.map(v => {
    const a = v[0] - cm[0], b = v[1] - cm[1], c = v[2] - cm[2];
    return [
      R[0][0]*a + R[0][1]*b + R[0][2]*c + cr[0],
      R[1][0]*a + R[1][1]*b + R[1][2]*c + cr[1],
      R[2][0]*a + R[2][1]*b + R[2][2]*c + cr[2],
    ];
  });
  const moved = apply(mob);
  let ss = 0;
  for (let k = 0; k < moved.length; k++)
    for (let i = 0; i < 3; i++) ss += (moved[k][i] - ref[k][i]) ** 2;
  return { apply, rmsd: Math.sqrt(ss / moved.length), n: moved.length };
}
