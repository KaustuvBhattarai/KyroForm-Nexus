/* 3D structure panel. Structures are fetched live from AlphaFold DB, which serves
 * them with access-control-allow-origin: *, so nothing is bundled with the app.
 * Superposition uses Foldseek's own residue correspondence, not a fresh alignment,
 * so what is drawn is the alignment the screen actually scored. */
import { superpose } from "./superpose.js";

const AFDB = acc => `https://alphafold.ebi.ac.uk/files/AF-${acc}-F1-model_v6.pdb`;
const cache = new Map();

export async function fetchPDB(acc) {
  if (!cache.has(acc)) {
    cache.set(acc, fetch(AFDB(acc)).then(r => {
      if (!r.ok) throw new Error(`AlphaFold DB returned ${r.status} for ${acc}`);
      return r.text();
    }));
  }
  return cache.get(acc);
}

/** CA coordinates by residue number, from PDB text. */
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

/** Rewrite every ATOM coordinate through `fn`, leaving the rest of the file alone. */
function transformPDB(pdb, fn) {
  const f = v => v.toFixed(3).padStart(8);
  return pdb.split("\n").map(line => {
    if (!line.startsWith("ATOM") && !line.startsWith("HETATM")) return line;
    const p = fn([parseFloat(line.slice(30, 38)), parseFloat(line.slice(38, 46)), parseFloat(line.slice(46, 54))]);
    return line.slice(0, 30) + f(p[0]) + f(p[1]) + f(p[2]) + line.slice(54);
  }).join("\n");
}

/**
 * Expand the stored ungapped blocks into corresponding residue numbers.
 * Each block is [queryStart, targetStart, length], 1-based inclusive, as
 * webapp/build_alignments.py writes them from Foldseek's own alignment.
 */
export function pairedResidues(aln) {
  const out = [];
  for (const [qs, ts, len] of aln.b) {
    for (let i = 0; i < len; i++) out.push([qs + i, ts + i]);
  }
  return out;
}

export function makeViewer(el) {
  // The structure panel depends on a CDN script. If it is blocked or fails, the
  // tables and statistics must still work -- a dead viewer is not a dead app.
  if (typeof $3Dmol === "undefined") {
    el.innerHTML = `<div style="display:grid;place-items:center;height:100%;padding:24px;
      text-align:center;color:var(--text-3);font-size:12px">3D viewer unavailable:
      the 3Dmol library could not be loaded.<br>Everything else on this page still works.</div>`;
    return { show: async () => null, resize: () => {} };
  }
  // Transparent so the page's own bloom shows through the canvas.
  const v = $3Dmol.createViewer(el, { backgroundAlpha: 0, antialias: true });
  let token = 0;

  const MINT = "#00b894", VIOLET = "#9887ef", OUTSIDE = "#2b3a46";

  /** Dim the whole chain, then light up only the residues the alignment actually covers. */
  function paint(model, resis, color) {
    model.setStyle({}, { cartoon: { color: OUTSIDE, thickness: 0.18, opacity: 0.55 } });
    if (resis && resis.length) {
      model.setStyle({ resi: resis }, { cartoon: { color, thickness: 0.42 } });
    } else {
      model.setStyle({}, { cartoon: { color, thickness: 0.42 } });
    }
  }

  async function show(queryAcc, targetAcc, aln) {
    const mine = ++token;
    v.clear();
    const [qp, tpRaw] = await Promise.all([fetchPDB(queryAcc), targetAcc ? fetchPDB(targetAcc) : null]);
    if (mine !== token) return null;          // a newer selection won while we waited

    let tp = tpRaw, fit = null, qResi = null, tResi = null;
    if (tpRaw && aln) {
      const pairs = pairedResidues(aln);
      const qc = caByResi(qp), tc = caByResi(tpRaw);
      const mob = [], ref = [];
      qResi = []; tResi = [];
      for (const [qr, tr] of pairs) {
        const a = tc.get(tr), b = qc.get(qr);
        if (a && b) { mob.push(a); ref.push(b); qResi.push(qr); tResi.push(tr); }
      }
      if (mob.length >= 3) {
        fit = superpose(mob, ref);
        tp = transformPDB(tpRaw, p => fit.apply([p])[0]);
      }
    }

    paint(v.addModel(qp, "pdb"), qResi, MINT);
    if (tp) paint(v.addModel(tp, "pdb"), tResi, VIOLET);

    // Frame the aligned core rather than the full chains, so a long disordered tail
    // cannot shrink the part the measurement is about.
    if (qResi && qResi.length) v.zoomTo({ resi: qResi }); else v.zoomTo();
    v.zoom(1.18);   // fill the frame; the hero exists to show this
    v.render();
    return fit;
  }

  return { show, resize: () => v.resize() };
}
