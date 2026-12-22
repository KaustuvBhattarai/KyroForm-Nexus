import { makeViewer } from "./viewer.js";
import { renderControls, renderRobustness, renderAudit } from "./views.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const fmtE = e => (e === 0 ? "0" : e < 1e-4 || e >= 1e4 ? e.toExponential(1) : e.toPrecision(3));
const pct = x => (x * 100).toFixed(0) + "%";
const sgn = x => (x >= 0 ? "+" : "") + x.toFixed(4);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

/* UniProt gives histones a dozen synonyms each ("H4C1; H4C2; ..."), which is real
   data, not a glitch. Show the first and count the rest; the full list is the title. */
function geneLabel(gene) {
  const parts = gene.split(";").map(s => s.trim()).filter(Boolean);
  const extra = parts.length > 1 ? ` <span style="color:var(--text-3)">+${parts.length - 1}</span>` : "";
  return { short: esc(parts[0] || gene) + extra, title: esc(gene) };
}

const state = {
  queries: [], hits: {}, enrich: null, aln: null,
  q: null, hit: null,
  sortQ: "tm", dirQ: -1, sortH: "tm", dirH: -1,
};

async function json(p) {
  const r = await fetch(p);
  if (!r.ok) throw new Error(`${p}: ${r.status}`);
  return r.json();
}

/* ---------------- headline ---------------- */
function headline() {
  const e = state.enrich.primary;
  const nHits = Object.values(state.hits).reduce((a, b) => a + b.length, 0);
  const tiles = [
    { l: "Primary risk difference", v: sgn(e.rd), cls: "neutral",
      s: `95% CI [${e.ci[0].toFixed(4)}, ${e.ci[1].toFixed(4)}] &middot; <span class="num">p = ${e.p.toFixed(4)}</span>` },
    { l: "Cases passing the gate", v: e.casePass.split("/")[0], cls: "pos",
      s: `of <span class="num">${e.cases}</span> matched autoantigens` },
    { l: "Controls passing", v: e.ctrlPass.split("/")[0], cls: "neutral",
      s: `of <span class="num">${e.controls}</span> matched controls` },
    { l: "Structural hits screened", v: nHits.toLocaleString(), cls: "neutral",
      s: `across <span class="num">${state.queries.length}</span> query proteins` },
  ];
  $("#headline").innerHTML = tiles.map(t => `
    <div class="stat"><div class="label">${t.l}</div>
      <div class="v ${t.cls}">${t.v}</div><div class="sub">${t.s}</div></div>`).join("");
}

/* ---------------- query table ---------------- */
function filteredQueries() {
  const term = $("#q-search").value.trim().toLowerCase();
  const role = $("#q-role").value;
  const gate = $("#q-gate").value;
  return state.queries.filter(q =>
    (!term || q.acc.toLowerCase().includes(term) || q.gene.toLowerCase().includes(term)) &&
    (!role || q.role === role) &&
    (gate === "" || String(q.gate) === gate)
  ).sort((a, b) => {
    const k = state.sortQ, x = a[k], y = b[k];
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * state.dirQ;
  });
}

function renderQueries() {
  const rows = filteredQueries();
  $("#q-count").textContent = `${rows.length} shown`;
  $("#q-table tbody").innerHTML = rows.map(q => `
    <tr data-acc="${q.acc}" ${state.q === q.acc ? 'aria-selected="true"' : ""}>
      <td title="${geneLabel(q.gene).title}"><b>${geneLabel(q.gene).short}</b>
          <span class="mono" style="color:var(--text-3)">${q.acc}</span></td>
      <td><span class="chip ${q.role}">${q.role}</span></td>
      <td class="num">${q.n}</td>
      <td><div style="display:flex;align-items:center;gap:8px">
            <span class="num" style="min-width:42px">${q.tm.toFixed(3)}</span>
            <span class="bar"><i style="width:${Math.min(100, q.tm * 100)}%"></i></span></div></td>
      <td>${q.gate ? '<span class="chip pass">pass</span>' : '<span class="chip fail">&mdash;</span>'}</td>
    </tr>`).join("");
  $$("#q-table tbody tr").forEach(tr => { tr.onclick = () => selectQuery(tr.dataset.acc); });
}

/* ---------------- hit table ---------------- */
function renderHits() {
  const list = (state.hits[state.q] || []).slice().sort((a, b) => {
    const k = state.sortH, x = a[k], y = b[k];
    return (typeof x === "string" ? x.localeCompare(y) : x - y) * state.dirH;
  });
  const q = state.queries.find(x => x.acc === state.q);
  $("#hit-title").textContent = q ? `Bacterial hits \u2014 ${geneLabel(q.gene).title.split(";")[0]}` : "Bacterial structural hits";
  // The index keeps the top 15 by E-value plus the top 15 from prevalent gut genera,
  // so this table is a ranked excerpt, never the full hit list. Say so.
  $("#hit-count").innerHTML = q
    ? `${list.length} shown of <span class="num">${q.n.toLocaleString()}</span> &middot; top by E-value`
    : "";
  $("#hit-table tbody").innerHTML = list.map(h => `
    <tr data-t="${h.t}" ${state.hit === h.t ? 'aria-selected="true"' : ""}>
      <td class="mono">${h.t}${h.gut ? ' <span class="chip pass" title="prevalent gut genus">gut</span>' : ""}</td>
      <td style="max-width:190px;overflow:hidden;text-overflow:ellipsis">${h.org}</td>
      <td class="num">${h.tm.toFixed(3)}</td>
      <td class="num">${fmtE(h.e)}</td>
      <td class="num">${pct(h.fid)}</td>
    </tr>`).join("");
  $$("#hit-table tbody tr").forEach(tr => { tr.onclick = () => selectHit(tr.dataset.t); });
}

/* ---------------- selection ---------------- */
let viewer;

function selectQuery(acc) {
  state.q = acc;
  state.hit = null;
  renderQueries();
  renderHits();
  const first = (state.hits[acc] || [])[0];
  if (first) selectHit(first.t); else drawViewer();
}

function selectHit(t) {
  state.hit = t;
  renderHits();
  drawViewer();
}

/** Five-axis radar of one alignment. Each axis is scaled to [0,1] with its rule stated. */
function radar(h) {
  const axes = [
    ["TM", Math.min(1, h.tm)],
    ["IDENT", h.fid],
    ["Q-COV", h.qc],
    ["T-COV", h.tc],
    // E-values span 80 orders of magnitude here; log-scale it or the axis is unreadable.
    ["SIGNIF", Math.max(0, Math.min(1, Math.log10(1 / Math.max(h.e, 1e-60)) / 40))],
  ];
  const R = 42, cx = 100, cy = 66, n = axes.length;
  const pt = (i, r) => {
    const a = -Math.PI / 2 + (i * 2 * Math.PI) / n;
    return [cx + Math.cos(a) * R * r, cy + Math.sin(a) * R * r];
  };
  const ring = r => axes.map((_, i) => pt(i, r).join(",")).join(" ");
  const shape = axes.map(([, v], i) => pt(i, Math.max(v, 0.012)).join(",")).join(" ");
  return `<svg class="radar" width="200" height="134" viewBox="0 0 200 134" role="img"
    aria-label="Radar of alignment metrics: ${axes.map(([k, v]) => `${k} ${(v * 100).toFixed(0)}%`).join(", ")}">
    ${[0.25, 0.5, 0.75, 1].map(r => `<polygon class="grid-line" points="${ring(r)}"/>`).join("")}
    ${axes.map((_, i) => `<line class="axis" x1="${cx}" y1="${cy}" x2="${pt(i, 1)[0]}" y2="${pt(i, 1)[1]}"/>`).join("")}
    <polygon class="shape" points="${shape}"/>
    ${axes.map(([, v], i) => { const [x, y] = pt(i, Math.max(v, 0.012)); return `<circle class="dot" cx="${x}" cy="${y}" r="2.1"/>`; }).join("")}
    ${axes.map(([k], i) => {
      const [x, y] = pt(i, 1.28);
      return `<text x="${x}" y="${y}" text-anchor="${x < cx - 6 ? "end" : x > cx + 6 ? "start" : "middle"}" dy="3">${k}</text>`;
    }).join("")}
  </svg>`;
}

async function drawViewer() {
  const q = state.queries.find(x => x.acc === state.q);
  const h = (state.hits[state.q] || []).find(x => x.t === state.hit);
  if (!q) return;
  const aln = h && state.aln ? state.aln[`${q.acc}|${h.t}`] : null;
  const gl = geneLabel(q.gene);

  $("#readout").innerHTML = h ? `
    <div class="pair"><b>${gl.short}</b> ${q.acc} <span style="color:var(--text-3)">&times;</span> ${h.t}</div>
    <div class="tm">${h.tm.toFixed(3)}</div>
    <div class="tmlabel">TM-score &middot; structural similarity</div>
    ${radar(h)}
    <div class="metrics">
      <div><span class="k">E-value</span><span class="v">${fmtE(h.e)}</span></div>
      <div><span class="k">Identity</span><span class="v">${pct(h.fid)}</span></div>
      <div><span class="k">Query cov</span><span class="v">${pct(h.qc)}</span></div>
      <div><span class="k">Target cov</span><span class="v">${pct(h.tc)}</span></div>
    </div>
    <div style="margin-top:var(--sp-4);padding-top:var(--sp-3);border-top:1px solid var(--border)">
      <div class="k label">Organism</div>
      <div class="note" style="margin-top:4px"><em>${h.org}</em>${h.gut ? ' <span class="chip pass">gut genus</span>' : ""}</div>
      <div class="note" id="fitline" style="margin-top:10px;color:var(--text-3)"></div>
    </div>` : `
    <div class="pair"><b>${gl.short}</b> ${q.acc}</div>
    <div class="note" style="margin-top:10px">No hit selected.</div>`;

  const lg = $("#viewer-legend");
  lg.hidden = !h;
  lg.innerHTML = h
    ? `<span><i style="background:var(--series-1)"></i>${gl.short} &middot; human</span>
       <span><i style="background:var(--series-2)"></i>${h.t} &middot; ${h.gen || "bacterial"}</span>
       <span style="color:var(--text-3)"><i style="background:var(--text-3)"></i>outside the alignment</span>`
    : "";

  try {
    const fit = await viewer.show(q.acc, h ? h.t : null, aln);
    const line = $("#fitline");
    if (!line) return;
    if (fit) line.innerHTML = `<span class="num">${fit.n}</span> aligned pairs &middot;
      C&alpha; RMSD <span class="num">${fit.rmsd.toFixed(2)} &#8491;</span>`;
    else if (h) line.textContent = "Shown unsuperposed: no stored alignment for this pair.";
  } catch (err) {
    const line = $("#fitline");
    if (line) line.innerHTML = `<span style="color:var(--critical)">Could not load structure: ${err.message}</span>`;
  }
}

/* ---------------- nav ---------------- */
const built = new Set();
function buildOnce(view) {
  if (built.has(view)) return;
  built.add(view);
  if (view === "controls") renderControls($("#view-controls"), state.controls, openPair);
  if (view === "robustness") renderRobustness($("#view-robustness"), state.rb);
  if (view === "audit") renderAudit($("#view-audit"), state.pa);
}

/** Jump from a positive-control card straight to that pair in the explorer. */
function openPair(acc, target) {
  nav("explorer");
  state.q = acc;
  renderQueries();
  selectHit(target);
  $("#viewer").scrollIntoView({ behavior: "smooth", block: "center" });
}

function nav(view) {
  if (!$(`#view-${view}`)) view = "explorer";
  buildOnce(view);
  $$(".nav button").forEach(b => b.setAttribute("aria-selected", String(b.dataset.view === view)));
  $$(".view").forEach(s => { s.hidden = s.id !== `view-${view}`; });
  if (view === "explorer") viewer.resize();
  history.replaceState(null, "", `#${view}`);
}

/* ---------------- sorting ---------------- */
function wireSort(sel, sortKey, dirKey, rerender) {
  $$(`${sel} th`).forEach(th => {
    th.onclick = () => {
      const k = th.dataset.k;
      if (state[sortKey] === k) state[dirKey] *= -1;
      else { state[sortKey] = k; state[dirKey] = -1; }
      $$(`${sel} th`).forEach(o => o.removeAttribute("aria-sort"));
      th.setAttribute("aria-sort", state[dirKey] === -1 ? "descending" : "ascending");
      rerender();
    };
  });
}

/* ---------------- boot ---------------- */
(async function init() {
  const [queries, hits, enrich] = await Promise.all([
    json("data/queries.json"), json("data/hits.json"), json("data/enrichment.json"),
  ]);
  Object.assign(state, { queries, hits, enrich });
  // Alignments are optional: the app degrades to unsuperposed structures without them.
  try { state.aln = await json("data/alignments.json"); } catch { state.aln = null; }
  const [rb, pa, ctl] = await Promise.all([
    json("data/robustness.json"), json("data/ppi_audit.json"), json("data/controls.json"),
  ]);
  Object.assign(state, { rb, pa, controls: ctl });

  viewer = makeViewer($("#viewer"));
  headline();
  wireSort("#q-table", "sortQ", "dirQ", renderQueries);
  wireSort("#hit-table", "sortH", "dirH", renderHits);
  ["#q-search", "#q-role", "#q-gate"].forEach(s => $(s).addEventListener("input", renderQueries));
  $$(".nav button").forEach(b => { b.onclick = () => nav(b.dataset.view); });

  renderQueries();
  // RO60 is the screen's positive control: open on it so the first thing shown is the
  // pair the pipeline is known to recover, not whatever sorts to the top.
  const start = state.queries.find(q => q.acc === "P10155") || state.queries[0];
  selectQuery(start.acc);
  nav((location.hash || "#explorer").slice(1));
  window.addEventListener("resize", () => viewer.resize());
})();
