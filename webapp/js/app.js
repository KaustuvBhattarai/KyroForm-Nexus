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
      <td class="num">${pct(h.qc)}</td>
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

async function drawViewer() {
  const q = state.queries.find(x => x.acc === state.q);
  const h = (state.hits[state.q] || []).find(x => x.t === state.hit);
  if (!q) return;

  $("#viewer-label").textContent = h ? `${q.acc} \u00d7 ${h.t}` : q.acc;
  const aln = h && state.aln ? state.aln[`${q.acc}|${h.t}`] : null;

  $("#viewer-note").innerHTML = h
    ? `<strong>${q.gene}</strong> (${q.acc}) against <strong>${h.org}</strong> ${h.t}.
       TM <span class="num">${h.tm.toFixed(3)}</span>, E <span class="num">${fmtE(h.e)}</span>,
       identity <span class="num">${pct(h.fid)}</span>, query coverage <span class="num">${pct(h.qc)}</span>.`
    : `<strong>${q.gene}</strong> (${q.acc}). No hit selected.`;

  const lg = $("#viewer-legend");
  lg.hidden = !h;
  lg.innerHTML = h
    ? `<div><i style="background:var(--series-1)"></i>${q.gene} &middot; human</div>
       <div><i style="background:var(--series-2)"></i>${h.t} &middot; ${h.gen || "bacterial"}</div>`
    : "";

  try {
    const fit = await viewer.show(q.acc, h ? h.t : null, aln);
    if (fit) {
      $("#viewer-note").innerHTML += ` Superposed on <span class="num">${fit.n}</span> aligned
        residue pairs, C&alpha; RMSD <span class="num">${fit.rmsd.toFixed(2)} &#8491;</span>.`;
    } else if (h) {
      $("#viewer-note").innerHTML += ` <span style="color:var(--text-3)">Shown unsuperposed:
        no stored alignment for this pair.</span>`;
    }
  } catch (err) {
    $("#viewer-note").innerHTML = `<span style="color:var(--critical)">Could not load structure: ${err.message}</span>`;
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
