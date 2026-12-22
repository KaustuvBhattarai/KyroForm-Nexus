"""Presents the completed commensal-mimicry screen. It reports measurements already made; it
trains, scores and predicts nothing."""
import pandas as pd
import streamlit as st
import data_io as D

st.set_page_config(page_title="Commensal mimicry screen", layout="wide")
R = D.result_text()
Q = lambda s: D.quote(s, R)


@st.cache_data
def load():
    summ = pd.DataFrame(D.tsv("summary"))
    for c in ("n_bact_hits", "gate_hit", "gut_gate_hit"):
        summ[c] = summ[c].astype(int)
    for c in ("best_bact_tm", "best_gut_tm"):
        summ[c] = summ[c].astype(float)
    hits = pd.DataFrame(D.tsv("top_hits"))
    for c in ("tm", "evalue", "fident", "qcov", "tcov"):
        hits[c] = hits[c].astype(float)
    hits["gut_genus"] = hits["gut_genus"].astype(int)
    return summ, hits


summ, hits = load()
ST = D.enrichment("enrich_strict")

st.title("How general is Ro60-type commensal mimicry?")
st.caption("A completed proteome-scale Foldseek screen. Everything below is read from stored result "
           "files; nothing is predicted or computed live. Replaces the retired KyroForm AI app "
           "(archive/gnn-v1), whose results did not exist.")

tab1, tab2, tab3, tab4 = st.tabs(["1. Question and answer", "2. Explore the screen",
                                  "3. Positive controls", "4. Limitations"])

# ------------------------------------------------------------------ 1
with tab1:
    st.header("The answer is a null")
    st.markdown("**Question.** Greiling et al. showed that gut commensal orthologs of the Ro60 autoantigen "
                "can trigger lupus autoimmunity. Is that kind of commensal structural mimicry general "
                "across human SLE autoantigens, or close to unique to Ro60?")
    st.markdown(f"**Answer.** SLE autoantigens are **not** more likely than matched human control proteins "
                f"to have a bacterial structural lookalike (TM-score > 0.60 and E < 1e-9).")
    c = st.columns(3)
    c[0].metric("Primary risk difference", ST["rd"], help="Fraction of cases with a gate-level bacterial hit "
                "minus the fraction of matched controls. Compartment, length and pLDDT matched, 1:3.")
    c[1].metric("95% CI (bootstrap over strata)", f"[{ST['rd_lo']}, {ST['rd_hi']}]")
    c[2].metric("p (stratified permutation)", ST["rd_p"])
    st.markdown(f"Cases with a gate-level bacterial hit: **{ST['case_hits']}/{ST['n_cases']}**. "
                f"Matched controls: **{ST['ctrl_hits']}/{ST['n_ctrl']}**. The confidence interval spans zero.")
    st.caption("Source: work/local/enrichment_plddt_strict.txt (output of enrich.py, pre-specified before the control search).")

    st.subheader("The same test under other control schemes")
    rows = []
    for label, key in (("Primary: strict 1:3 matching", "enrich_strict"),
                       ("Relaxed matching (1:1-3)", "enrich_relaxed"),
                       ("Unselected controls (no autoantigen exclusion)", "enrich_unselected"),
                       ("Gut-restricted (prevalent UHGG genera)", "enrich_gut")):
        e = D.enrichment(key)
        rows.append({"Analysis": label, "Cases hit": f"{e['case_hits']}/{e['n_cases']}",
                     "Controls hit": f"{e['ctrl_hits']}/{e['n_ctrl']}", "Risk difference": e["rd"],
                     "95% CI": f"[{e['rd_lo']}, {e['rd_hi']}]", "p": e["rd_p"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    st.caption("Source: the four work/local/enrichment_*.txt files. The 'unselected' run uses a different "
               "case/control set than the other three, so rows are not nested.")

    st.subheader("One statistic is not null, and it is not mimicry")
    s = D.enrichment("enrich_strict")
    st.markdown(f"The secondary statistic (mean best bacterial TM-score, cases minus controls) is "
                f"**{s['tm']}** (CI [{s['tm_lo']}, {s['tm_hi']}], p = {s['tm_p']}). RESULT.md traces this to "
                f"conservation rather than mimicry: the gap is larger against archaea than bacteria.")
    st.markdown(D.block("| Target domain", R))
    st.markdown(Q("The honest reading: SLE autoantigens in this set are more often ancient,\nconserved proteins with prokaryotic homologs *of any kind* than their matched controls are, and the\nsecondary statistic measures that, not mimicry.").replace("\n", " "))
    st.caption("Quoted verbatim from RESULT.md.")
    st.markdown("**The sentence the evidence supports** (README.md): *no excess of bacterial structural "
                "similarity in SLE autoantigens over compartment-, length- and confidence-matched controls, at "
                "the resolution of reviewed proteomes, for whole-protein-scale similarity.*")

# ------------------------------------------------------------------ 2
with tab2:
    st.header("Explore the screen")
    st.markdown("Pick a human SLE autoantigen. Its best bacterial structural matches are shown with those of "
                "its matched controls. **Single proteins illustrate; they do not test.** The statistic is "
                "the whole-set comparison in tab 1, and the primary-endpoint chart below compares the two groups.")
    scheme = st.radio("Control matching", ["Strict 1:3 (primary)", "Relaxed 1:1-3"], horizontal=True)
    gut_only = st.checkbox("Restrict bacterial hits to prevalent gut genera (UHGG, >= 0.1% of samples)")
    m = D.matches("match_strict" if scheme.startswith("Strict") else "match_relaxed")
    sidx = summ.set_index("query")
    # same inclusion rule as enrich.py: the case and at least one control must have been searched
    strata = {}
    for ctrl, case in m.items():
        if ctrl in sidx.index and case in sidx.index:
            strata.setdefault(case, []).append(ctrl)
    cases = sorted(strata, key=lambda a: (sidx.loc[a, "gene"] or "~", a))
    label = lambda a: f"{sidx.loc[a, 'gene'] or '(no gene symbol)'}  -  {a}"
    case = st.selectbox(f"SLE autoantigen ({len(cases)} with matched controls)", cases,
                        index=cases.index("P10155") if "P10155" in cases else 0, format_func=label)
    tmcol, gatecol = ("best_gut_tm", "gut_gate_hit") if gut_only else ("best_bact_tm", "gate_hit")

    def show(acc, n):
        h = hits[hits["query"] == acc]
        if gut_only:
            h = h[h["gut_genus"] == 1]
        h = h.sort_values("evalue").head(n)
        if h.empty:
            st.info("No bacterial hit in the stored table for this protein"
                    + (" in a prevalent gut genus." if gut_only else "."))
            return
        h = h.assign(gate=((h["tm"] > 0.60) & (h["evalue"] < 1e-9)).map({True: "yes", False: ""}))
        st.dataframe(h[["target", "organism", "tm", "evalue", "qcov", "tcov", "fident", "gate"]].rename(
            columns={"target": "UniProt target", "organism": "Organism", "tm": "TM-score", "evalue": "E-value",
                     "qcov": "Query cov.", "tcov": "Target cov.", "fident": "Seq. identity",
                     "gate": "Passes gate"}),
            hide_index=True, width='stretch',
            column_config={"E-value": st.column_config.NumberColumn(format="%.2e"),
                           "TM-score": st.column_config.NumberColumn(format="%.3f")})

    def head(acc):
        r = sidx.loc[acc]
        return (f"{r['gene'] or acc} ({acc}): best bacterial TM at any E-value **{r[tmcol]:.3f}**, "
                f"{'passes' if r[gatecol] else 'does not pass'} the gate (TM > 0.60, E < 1e-9)")

    st.subheader("Case")
    st.markdown(head(case))
    show(case, 10)
    st.subheader(f"Matched controls ({len(strata[case])})")
    st.caption("Reviewed human proteins matched to the case on compartment, length (+/-25%) and mean pLDDT "
               "(+/-5), excluding all IEDB autoantigens for SLE/RA/T1D/MS.")
    for ctrl in strata[case]:
        st.markdown(head(ctrl))
        show(ctrl, 5)
    st.caption("Hits are ranked by E-value (TM-score of a short fragment can be high at poor coverage; check Query cov.). Stored subset: 15 lowest-E hits, plus 15 within gut genera, built by "
               "app/build_index.py from the raw .m8 files; hit counts and best-TM above are over all hits.")

    st.subheader("All matched strata")
    cs = sorted(strata)
    ks = [k for c_ in cs for k in strata[c_]]
    g = lambda a: int(sidx.loc[a, gatecol].sum())
    st.markdown("**Primary endpoint: fraction with a gate-level bacterial hit.**")
    st.bar_chart(pd.DataFrame({"Fraction with gate-level hit": {"SLE cases": g(cs) / len(cs),
                                                                  "Matched controls": g(ks) / len(ks)}}))
    st.markdown(f"Cases **{g(cs)}/{len(cs)}**, controls **{g(ks)}/{len(ks)}** under this scheme"
                f"{', gut-restricted' if gut_only else ''}, counted from the stored per-protein table "
                f"(tab 1 reports the enrich.py figures with p-values; enrich.py skips proteins with no bacterial row at all, so its "
                f"denominators can be smaller, while the hit counts agree).")
    st.markdown("**Secondary: best bacterial TM-score at any E-value.** Cases sit higher; tab 1 explains why "
                "that is conservation (it is as large or larger against archaea), not mimicry.")
    bins = [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.01]
    names = [f"{bins[i]:.1f}-{min(bins[i+1], 1.0):.1f}" for i in range(len(bins) - 1)]
    dist = {}
    for nm, accs in (("Cases", cs), ("Matched controls", ks)):
        v = pd.cut(sidx.loc[accs, tmcol].astype(float), bins=bins, labels=names, right=False)
        dist[nm] = v.value_counts(normalize=True).reindex(names)
    st.bar_chart(pd.DataFrame(dist), y_label="Fraction of proteins", x_label="Best bacterial TM-score")

# ------------------------------------------------------------------ 3
with tab3:
    st.header("Positive controls: the instrument can find mimicry, and can miss it")
    st.markdown("Fixed in advance. Values are read from the raw search output.")

    def hit(q_, t_):
        r = hits[(hits["query"] == q_) & (hits["target"] == t_)]
        assert len(r) == 1, f"{q_} -> {t_} not found in stored top hits"
        return r.iloc[0]

    ro, pdc = hit("P10155", "Q9RUW8"), hit("P10515", "Q9R9N3")
    ins = D.insulin()
    c = st.columns(3)
    c[0].metric("Ro60 (P10155) -> Deinococcus Q9RUW8", f"TM {ro['tm']:.3f}", f"E = {ro['evalue']:.1e}, qcov {ro['qcov']:.2f}", delta_color="off")
    c[1].metric("PDC-E2 (P10515) -> Q9R9N3", f"TM {pdc['tm']:.3f}", f"E = {pdc['evalue']:.1e}, qcov {pdc['qcov']:.2f}", delta_color="off")
    c[2].metric("Insulin (P01308), lowest-E bacterial hit", f"TM {ins['best_e_tm']:.3f}", f"E = {ins['best_e']:.1f}", delta_color="off")
    st.markdown(f"* **Ro60** must be recovered: it is, with the *Deinococcus radiodurans* Rsr ortholog "
                f"(`{ro['target']}`, {ro['organism']}).\n"
                f"* **PDC-E2** should be recovered: it is (`{pdc['target']}`, {pdc['organism']}).\n"
                f"* **Insulin** must be missed: it is. Of {ins['n']} bacterial hits, {ins['gate_hits']} pass the gate; "
                f"the lowest-E hit has TM {ins['best_e_tm']:.3f}, and the highest TM of any bacterial hit is "
                f"{ins['max_tm']:.3f} (at a non-significant E-value).")
    st.caption("Ro60 and PDC-E2: work/local/cases_sp2.m8 via app/data/top_hits.tsv. Insulin: work/local/insulin_sp.m8 "
               "read directly. P10515 is also in the SLE case set, so it is not independent of the screen (RESULT.md).")
    st.markdown("From RESULT.md, verbatim:")
    st.markdown(D.block("| Control | Best bacterial hit", R))
    st.markdown(Q("The insulin result is the useful one. It is a measured bound: a 15-residue mimic inside a\nnon-homologous enzyme does not register structurally at all.").replace("\n", " "))
    st.markdown("**What this does not show.** Both recovered controls are whole-protein orthologs, the easy "
                "regime. The one sub-domain control (Ro60 vWFA domain vs bacterial vWA) returned no bacterium "
                "at the gate; see Limitations.")

# ------------------------------------------------------------------ 4
with tab4:
    st.header("Limitations")
    st.subheader("1. The screen could not see most gut commensals")
    st.markdown("The search database holds reviewed (Swiss-Prot) proteins only. Reviewed vs unreviewed UniProt "
                "entries per genus, copied verbatim from RESULT.md:")
    st.markdown(D.block("| Genus | Reviewed", R))
    st.markdown(Q("*Faecalibacterium prausnitzii*, among the most abundant commensals in the human gut, contributes\n**one**. *Roseburia* contributes two.").replace("\n", " "))
    st.markdown(Q("So the screen as run is not 30% blind to gut commensals; for the dominant commensal genera it is\neffectively **totally** blind").replace("\n", " ") + " ...")
    st.markdown(Q("*mimicry of SLE autoantigens by well-characterised bacteria is not general.*") +
                " Claims about the gut microbiome as a whole are outside what this database can support.")
    st.markdown("RESULT.md on the gut-restricted analysis: " + Q('the surviving "gut-resident" hits come from *Bacteroides*,\n*Escherichia*, *Klebsiella* and *Salmonella* — the gut genera that happen to be well studied.').replace("\n", " "))
    st.subheader("2. Whole-protein scale only")
    st.markdown(Q("`Q9RUW8` is this project's own positive control; queried as a 118-residue domain it\nfails the gate at E = 3.2e-08").replace("\n", " ") + ".")
    st.markdown(Q("**Bounded statement this control supports:** *the structural channel resolves whole-protein orthology\n(Ro60/TROVE, PDC-E2/lipoyl) and does not resolve sub-domain motif mimicry of the kind Szymula\nreported; the null applies to the former and is uninformative about the latter.*").replace("\n", " "))
    st.subheader("3. Other limits recorded in RESULT.md")
    st.markdown("* " + Q("A gut-restricted screen therefore\n**excludes by construction the most potent known instance of the phenomenon it is testing.**").replace("\n", " "))
    st.markdown("* " + Q("So the sequence channel has **no working positive control for the mimicry class it was built to\ndetect**, and its null is therefore a statement about an uncalibrated instrument.").replace("\n", " "))
    st.markdown("* " + Q("**Verdict: drop the cross-disease comparison.**") + " Single disease only (SLE).")
    st.markdown("* Thresholds were inherited from the Ro60 gate, not validated. RESULT.md: " + Q("So the headline null holds at the pre-specified threshold and at every stricter one, but reverses\nto a nominal positive at the loosest E-value cut.").replace("\n", " ") + " A related loose-threshold result was traced to database size: " + Q("**The loose-threshold\npositive was target-count artefact.**").replace("\n", " "))
    st.subheader("Not in this app")
    st.markdown("No structure viewer (it would need coordinate files or a network fetch; the app makes no network "
                "calls). No gene/protein names beyond UniProt gene symbols. No prediction of any kind.")
