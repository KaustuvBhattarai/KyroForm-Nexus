/* End-to-end check of the superposition chain against real structures.
 *
 * Fetches two AlphaFold models, superposes them on the blocks that
 * webapp/build_alignments.py extracted from the screen's own Foldseek alignment,
 * and asserts the result is physically sensible. A browser gets the structures
 * for free; node has to say it is a browser, because the files endpoint 403s
 * anything else.
 *
 * Run: node webapp/js/e2e.test.mjs
 */
import { readFileSync } from "node:fs";
import { superpose } from "./superpose.js";
import { pairedResidues } from "./viewer.js";

const UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";
const aln = JSON.parse(readFileSync(new URL("../data/alignments.json", import.meta.url)));

const get = async acc => {
  const r = await fetch(`https://alphafold.ebi.ac.uk/files/AF-${acc}-F1-model_v6.pdb`, { headers: { "User-Agent": UA } });
  if (!r.ok) throw new Error(`${acc}: HTTP ${r.status}`);
  return r.text();
};

function caByResi(pdb) {
  const m = new Map();
  for (const line of pdb.split("\n")) {
    if (!line.startsWith("ATOM") || line.slice(12, 16).trim() !== "CA") continue;
    m.set(parseInt(line.slice(22, 26), 10), [
      parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54)),
    ]);
  }
  return m;
}

let fails = 0;
const check = (name, ok, detail) => {
  if (!ok) fails++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? "  " + detail : ""}`);
};

async function pair(q, t, label, expect) {
  const key = `${q}|${t}`;
  const a = aln[key];
  if (!a) return check(label, false, `no alignment stored for ${key}`);
  const [qp, tp] = await Promise.all([get(q), get(t)]);
  const qc = caByResi(qp), tc = caByResi(tp);
  const mob = [], ref = [];
  for (const [qr, tr] of pairedResidues(a)) {
    const x = tc.get(tr), y = qc.get(qr);
    if (x && y) { mob.push(x); ref.push(y); }
  }
  const fit = superpose(mob, ref);
  const d = `TM ${a.tm.toFixed(3)}  pairs ${fit.n}  RMSD ${fit.rmsd.toFixed(2)} A`;
  check(label, expect(fit, a), d);
  return fit;
}

// A real structural match must superpose tightly: Ro60 against the Deinococcus
// ortholog is TM 0.953 in the record, so CA RMSD over the aligned core should be
// small. A loose threshold would pass even if the transform were wrong.
await pair("P10155", "Q9RUW8", "Ro60 x D. radiodurans Rsr superposes tightly",
  f => f.rmsd < 3.0 && f.n > 300);

// The same machinery on a weak match must NOT produce a tight fit. Without this,
// a bug that collapsed every structure onto itself would pass the test above.
const weak = Object.entries(aln).filter(([, v]) => v.tm < 0.25 && v.rows > 60)[0];
if (weak) {
  const [q, t] = weak[0].split("|");
  await pair(q, t, `weak match (${q} x ${t}) does not superpose tightly`,
    f => f.rmsd > 3.0);
} else {
  check("weak-match control", false, "no low-TM alignment available to test");
}

console.log(fails ? `\n${fails} FAILED` : "\nall checks passed");
process.exit(fails ? 1 : 0);
