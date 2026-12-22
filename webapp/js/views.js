/* The three non-explorer views. Each renders from a JSON artifact built offline by
   webapp/build_data.py; nothing here computes a statistic. */

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const sgn = (x, d = 4) => (x >= 0 ? "+" : "") + x.toFixed(d);
const eLabel = e => {
  const k = Math.round(Math.log10(e));
  return `1e${k}`;
};

/* ============================ POSITIVE CONTROLS ============================ */

export function renderControls(el, controls, onOpen) {
  el.innerHTML = `
    <div class="panel" style="margin-bottom:var(--sp-4)">
      <header><h2>Does the instrument work?</h2><span class="label">gate</span></header>
      <div class="body">
        <p class="note" style="max-width:76ch;margin:0">
          A screen that cannot fail is not evidence. Before any result was read, the pipeline had to
          recover a structural match that is known to exist, and had to <strong>miss</strong> one that
          is known not to be structural. All three outcomes below were fixed in advance.
        </p>
      </div>
    </div>
    <div class="grid cols-3">
      ${controls.map((c, i) => `
        <div class="panel">
          <header>
            <h2>${c.name}</h2>
            <span class="chip ${c.verdict === "recovered" ? "pass" : "fail"}">${c.verdict}</span>
          </header>
          <div class="body">
            <div class="label">required</div>
            <div class="note" style="margin:4px 0 14px"><strong>${c.must}</strong></div>
            <div class="grid cols-2" style="gap:var(--sp-3)">
              <div><div class="label">TM-score</div>
                   <div class="num" style="font-size:var(--fs-xl);color:${c.verdict === "recovered" ? "var(--series-1)" : "var(--text-2)"}">${c.tm.toFixed(3)}</div></div>
              <div><div class="label">E-value</div>
                   <div class="num" style="font-size:var(--fs-xl)">${c.e}</div></div>
            </div>
            <div class="label" style="margin-top:14px">target</div>
            <div class="note" style="margin-top:4px"><span class="mono">${c.target}</span> &middot; <em>${c.org}</em></div>
            <p class="note" style="margin-top:12px">${c.note}</p>
            ${c.target !== "\u2014"
              ? `<button class="act" data-open="${c.acc}|${c.target}" style="margin-top:14px">View superposition</button>`
              : ""}
          </div>
        </div>`).join("")}
    </div>
    <div class="panel" style="margin-top:var(--sp-4)">
      <div class="body">
        <p class="caveat" style="margin:0"><b>Why the insulin miss matters.</b> It is easy to build a
        screen that finds something for every query. This one is handed a protein with a famous
        <em>sequence</em> mimic &mdash; the <em>P. distasonis</em> hprt4-18 peptide &mdash; and returns
        TM 0.136, which is noise. A pipeline that "recovered" insulin would have been reporting its own
        permissiveness, not biology.</p>
      </div>
    </div>`;
  $$("[data-open]", el).forEach(b => {
    b.onclick = () => onOpen(...b.dataset.open.split("|"));
  });
}

/* ============================== ROBUSTNESS ================================ */

export function renderRobustness(el, rb) {
  const tms = [...new Set(rb.cells.map(c => c.tm))].sort((a, b) => a - b);
  const es = [...new Set(rb.cells.map(c => c.e))].sort((a, b) => b - a); // loosest first
  const at = (tm, e) => rb.cells.find(c => c.tm === tm && c.e === e);

  // Sequential single-hue ramp on -log10(p): light = weak evidence, dark = strong.
  const L = c => Math.min(1, Math.log10(1 / Math.max(c.p, 1e-4)) / 3.2);
  const fill = c => `color-mix(in srgb, var(--series-1) ${8 + L(c) * 80}%, var(--surface-1))`;

  const cell = c => {
    const ring = c.pre ? "box-shadow:inset 0 0 0 2px var(--accent)" :
                 c.p < 0.05 ? "box-shadow:inset 0 0 0 1.5px var(--warning)" : "";
    return `<td class="hm" data-tm="${c.tm}" data-e="${c.e}"
      style="background:${fill(c)};${ring}" tabindex="0"
      title="TM > ${c.tm}, E < ${eLabel(c.e)} | RD ${sgn(c.rd)} | p ${c.p.toFixed(4)}">
      <span class="num">${c.p < 0.001 ? c.p.toExponential(0) : c.p.toFixed(3)}</span></td>`;
  };

  el.innerHTML = `
    <div class="grid" style="grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);align-items:start">
      <div class="panel">
        <header><h2>Threshold surface</h2><span class="label">${rb.n} cells &middot; 10,000 permutations each</span></header>
        <div class="body">
          <table class="data hmtable">
            <thead><tr><th style="cursor:default">TM &gt;</th>
              ${es.map(e => `<th style="cursor:default;text-align:center">E &lt; ${eLabel(e)}</th>`).join("")}</tr></thead>
            <tbody>
              ${tms.map(tm => `<tr><td class="num" style="color:var(--text-2)">${tm.toFixed(2)}</td>
                ${es.map(e => cell(at(tm, e))).join("")}</tr>`).join("")}
            </tbody>
          </table>
          <div style="display:flex;gap:var(--sp-5);margin-top:var(--sp-4);flex-wrap:wrap">
            <span class="note"><span style="display:inline-block;width:11px;height:11px;border-radius:2px;
              box-shadow:inset 0 0 0 2px var(--accent);vertical-align:-1px;margin-right:6px"></span>pre-specified threshold</span>
            <span class="note"><span style="display:inline-block;width:11px;height:11px;border-radius:2px;
              box-shadow:inset 0 0 0 1.5px var(--warning);vertical-align:-1px;margin-right:6px"></span>nominally p &lt; 0.05</span>
            <span class="note">cell shade &mdash; brighter is a smaller p</span>
          </div>
        </div>
      </div>

      <div class="grid" style="gap:var(--sp-4)">
        <div class="panel" id="rb-detail"></div>
        <div class="panel">
          <header><h2>How to read this</h2></header>
          <div class="body">
            <p class="note" style="margin:0">
              <strong>${rb.nSig} of ${rb.n} cells reach p &lt; 0.05</strong>, and the surface is not flat.
              Enrichment appears at the loosest E-value cut, disappears at the pre-specified one, and
              returns &mdash; strongest &mdash; at the tightest.
            </p>
            <p class="caveat"><b>None of it survives the multiplicity.</b> Correcting for having looked
              at ${rb.n} cells gives &alpha; = ${rb.alpha.toFixed(5)}; the smallest p on the surface is
              ${Math.min(...rb.cells.map(c => c.p)).toFixed(4)}, so <strong>${rb.nBonf} cells survive</strong>.
              The threshold was fixed before the screen ran, and moving it afterwards is how a null
              becomes a finding.</p>
            <p class="note" style="margin-top:var(--sp-3)">
              Both significant regions sit where <em>conserved homolog</em> dominates: E &lt; 1e-30
              selects long near-exact alignments, TM &ge; 0.90 selects near-identical folds. This screen
              separately measured that its autoantigen set is more conserved than its matched controls
              &mdash; and more so against <em>archaea</em> than bacteria, which is not what commensal
              mimicry predicts. That is interpretation, not measurement.
            </p>
          </div>
        </div>
        <div class="panel">
          <header><h2>Provenance</h2></header>
          <div class="body"><pre class="mono" style="margin:0;font-size:var(--fs-micro);color:var(--text-3);
            white-space:pre-wrap;line-height:1.7">${rb.provenance.join("\n")}</pre></div>
        </div>
      </div>
    </div>`;

  const detail = c => {
    $("#rb-detail").innerHTML = `
      <header><h2>${c.pre ? "Pre-specified cell" : "Selected cell"}</h2>
        <span class="label">TM &gt; ${c.tm.toFixed(2)} &middot; E &lt; ${eLabel(c.e)}</span></header>
      <div class="body">
        <div class="label">risk difference</div>
        <div class="num" style="font-size:var(--fs-hero);font-weight:300;margin:6px 0;
          color:${c.p < 0.05 ? "var(--warning)" : "var(--text-1)"}">${sgn(c.rd)}</div>
        <div class="note">95% CI [${c.lo.toFixed(4)}, ${c.hi.toFixed(4)}] &middot;
          <span class="num">p = ${c.p.toFixed(4)}</span></div>
        <div class="grid cols-2" style="margin-top:var(--sp-4);gap:var(--sp-3)">
          <div><div class="label">cases with a hit</div>
            <div class="num" style="font-size:var(--fs-lg);color:var(--series-1)">${c.ch} / ${c.cases}</div></div>
          <div><div class="label">controls with a hit</div>
            <div class="num" style="font-size:var(--fs-lg);color:var(--series-2)">${c.nh} / ${c.controls}</div></div>
        </div>
        <p class="caveat" style="border-color:var(--border-strong)"><b style="color:var(--text-2)">Note.</b>
          Denominators stay ${c.cases}/${c.controls} across the whole grid: a protein enters the analysis
          if it has any bacterial hit at all, which is how the committed method defines membership.
          Tightening the threshold removes hits, never proteins.</p>
      </div>`;
  };
  detail(rb.cells.find(c => c.pre));
  $$(".hm", el).forEach(td => {
    const pick = () => {
      $$(".hm", el).forEach(o => o.classList.remove("sel"));
      td.classList.add("sel");
      detail(at(+td.dataset.tm, +td.dataset.e));
    };
    td.onclick = pick;
    td.onkeydown = ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); pick(); } };
  });
}

/* ============================== DATASET AUDIT ============================= */

export function renderAudit(el, pa) {
  const pos = pa.rows.filter(r => r.y === 1 && r.s != null);
  const neg = pa.rows.filter(r => r.y === 0 && r.s != null);
  const negAll = pa.rows.filter(r => r.y === 0);
  const med = a => { const v = a.map(r => r.s).sort((x, y) => x - y); return v[Math.floor(v.length / 2)]; };
  const mp = med(pos), mn = med(neg);
  const above = neg.filter(r => r.s > mp).length;

  // 0.001-wide bins across the only range the file occupies.
  const bins = 20, lo = 0.99, hi = 1.0;
  const hist = rows => {
    const h = new Array(bins).fill(0);
    for (const r of rows) h[Math.min(bins - 1, Math.floor((r.s - lo) / (hi - lo) * bins))]++;
    return h;
  };
  // There are 1,000 positives against 2,141 scored negatives. Plotting raw counts would
  // make the negatives tower for reasons of sample size, when the claim is about SHAPE.
  // Each class is therefore shown as a share of its own total.
  const cp = hist(pos), cn = hist(neg);
  const hp = cp.map(v => v / pos.length), hn = cn.map(v => v / neg.length);
  const peak = Math.max(...hp, ...hn);
  const W = 560, H = 190, pad = 34;
  const bw = (W - pad * 2) / bins;
  const bars = (h, counts, n, color, dx) => h.map((v, i) => {
    const bh = (v / peak) * (H - pad - 12);
    return `<rect x="${pad + i * bw + dx}" y="${H - pad - bh}" width="${bw / 2 - 1.5}" height="${Math.max(bh, v ? 1.5 : 0)}"
      rx="2" fill="${color}"><title>${counts[i]} of ${n} pairs (${(v * 100).toFixed(1)}%) in ${(lo + i * (hi - lo) / bins).toFixed(4)}\u2013${(lo + (i + 1) * (hi - lo) / bins).toFixed(4)}</title></rect>`;
  }).join("");

  el.innerHTML = `
    <div class="grid cols-4" style="margin-bottom:var(--sp-4)">
      ${[["Labelled pairs", pa.rows.length.toLocaleString(), "1,000 positive &middot; 3,000 negative"],
         ["&ldquo;Negatives&rdquo; found in the predicted table", `${neg.length.toLocaleString()} / ${negAll.length.toLocaleString()}`,
          "drawn from the same file as the positives"],
         ["Median score, positives", mp.toFixed(4), "the class the model was told to find"],
         ["Median score, negatives", mn.toFixed(4), `<span style="color:var(--warning)">higher than the positives</span>`]]
        .map(([l, v, s]) => `<div class="stat"><div class="label">${l}</div>
          <div class="v neutral" style="font-size:var(--fs-xl)">${v}</div><div class="sub">${s}</div></div>`).join("")}
    </div>

    <div class="grid" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr);align-items:start">
      <div class="panel">
        <header><h2>The two classes are the same distribution</h2><span class="label">confidence score</span></header>
        <div class="body">
          <svg viewBox="0 0 ${W} ${H}" width="100%" role="img"
               aria-label="Overlaid histograms of confidence scores for pairs labelled positive and negative, each shown as a share of its own class; the two distributions coincide.">
            <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="var(--border-strong)"/>
            ${bars(hp, cp, pos.length, "var(--series-1)", 0)}
            ${bars(hn, cn, neg.length, "var(--series-2)", bw / 2)}
            <line x1="${pad + (mp - lo) / (hi - lo) * (W - pad * 2)}" y1="12"
                  x2="${pad + (mp - lo) / (hi - lo) * (W - pad * 2)}" y2="${H - pad}"
                  stroke="var(--text-2)" stroke-dasharray="3 3"/>
            <text x="${pad}" y="${H - 12}" fill="var(--text-3)" font-size="10">0.990</text>
            <text x="4" y="22" fill="var(--text-3)" font-size="10">share of class</text>
            <text x="${W - pad - 18}" y="${H - 12}" fill="var(--text-3)" font-size="10">1.000</text>
            <text x="${pad + (mp - lo) / (hi - lo) * (W - pad * 2) + 5}" y="20" fill="var(--text-2)" font-size="10">positives&rsquo; median</text>
          </svg>
          <div style="display:flex;gap:var(--sp-4);margin-top:var(--sp-2)">
            <span class="note"><i style="display:inline-block;width:10px;height:10px;border-radius:2px;
              background:var(--series-1);vertical-align:-1px;margin-right:6px"></i>labelled positive</span>
            <span class="note"><i style="display:inline-block;width:10px;height:10px;border-radius:2px;
              background:var(--series-2);vertical-align:-1px;margin-right:6px"></i>labelled negative</span>
          </div>
          <p class="caveat"><b>${above.toLocaleString()} of the ${neg.length.toLocaleString()} scored negatives
            outscore the positives&rsquo; median.</b> No pair in the source file scores below 0.990 &mdash; it is a
            thresholded list, not a confidence distribution. A model trained on these labels is being asked to
            separate two samples from the same population.</p>
        </div>
      </div>

      <div class="panel">
        <header><h2>Draw a labelled pair</h2><span class="label">try to tell them apart</span></header>
        <div class="body">
          <p class="note" style="margin:0 0 var(--sp-3)">The label below was used as ground truth. Its score
            is what the predicted-interaction table said about the very same pair.</p>
          <button class="act" id="draw">Draw a random pair</button>
          <div id="drawn" style="margin-top:var(--sp-4)"></div>
          <p class="caveat" style="margin-top:var(--sp-4)"><b>Why this sinks the dataset.</b> The positives
            were taken from the predicted table. So were most of the negatives. The labels therefore encode
            which rows someone sampled, not which proteins interact &mdash; and no amount of model capacity
            recovers a signal the labels never carried.</p>
        </div>
      </div>
    </div>

    <div class="panel" style="margin-top:var(--sp-4)">
      <header><h2>Provenance</h2></header>
      <div class="body"><pre class="mono" style="margin:0;font-size:var(--fs-micro);color:var(--text-3);
        white-space:pre-wrap;line-height:1.7">${pa.provenance.join("\n")}</pre></div>
    </div>`;

  let seed = 1;
  const draw = () => {
    seed = (seed * 1103515245 + 12345) & 0x7fffffff;
    const r = pa.rows[seed % pa.rows.length];
    const cls = r.y === 1 ? "pass" : "fail";
    $("#drawn").innerHTML = `
      <div style="border:1px solid var(--border-strong);border-radius:var(--r-md);padding:var(--sp-4)">
        <div class="mono" style="font-size:var(--fs-sm);color:var(--text-2)">${r.h} &times; ${r.b}</div>
        <div style="display:flex;align-items:baseline;gap:var(--sp-4);margin-top:var(--sp-3)">
          <div><div class="label">label used for training</div>
            <div style="margin-top:5px"><span class="chip ${cls}">${r.y === 1 ? "positive" : "negative"}</span></div></div>
          <div><div class="label">its score in the predicted table</div>
            <div class="num" style="font-size:var(--fs-xl);margin-top:2px">${r.s != null ? r.s.toFixed(4) : "not present"}</div></div>
        </div>
        ${r.s != null ? `<p class="note" style="margin:var(--sp-3) 0 0">${
          r.y === 0 && r.s > mp
            ? "<strong style='color:var(--warning)'>This pair is labelled negative and outscores the median positive.</strong>"
            : r.y === 0
              ? "Labelled negative \u2014 and present in the same predicted table the positives came from."
              : "Labelled positive, from the predicted table."}</p>` : ""}
      </div>`;
  };
  $("#draw").onclick = draw;
  draw();
}
