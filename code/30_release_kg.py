"""Export the temporal knowledge graph (data_processed/kg) for publication in kg_release/.

  rdf/       N-Triples layers (gzip) following rdf/aikg_ontology.ttl, plus a VoID description
  tabular/   the same graph as Parquet tables (fast analysis), with a paper node table
  graphml/   yearly co-occurrence networks of the 340 AI concepts, for Gephi, Cytoscape, networkx or igraph
  aikg_graphml.zip, aikg_queries_examples.zip  zips for Zenodo, which stores files flat
  MD5SUMS.txt checksums of every file to upload
Steps can be run separately: python code/30_release_kg.py [core] [tabular] [papers] [use] [cooc] [graphml] [package]

Concepts get IRIs under https://w3id.org/emerging-ai-kg/concept/{lang}/{title}; papers, subfields and fields keep
their OpenAlex IRIs. Time-indexed relations become observation nodes (aikg:Cooccurrence, aikg:ConceptSubfieldUse,
aikg:PaperVolume). Every layer is checked against the source tables (triple counts per class).

Subfield definitions (data_processed/kg/schema.json, subfield_mode from 23):
  primary  ConceptSubfieldUse (use/...) and subfield PaperVolume (volume/{subfield}/{quarter}) count each paper in
           its primary subfield, as published.
  all      the same primary observations come from edges_concept_primary_subfield_quarter and
           denominator_primary_subfield_quarter_docs (without the subfield burst flag); the all-topic counts
           (a paper in every subfield of any of its topics) get their own types and IRIs:
           ConceptTopicSubfieldUse (topic-use/..., with the subfield burst flag, aikg_concept_topic_subfield_use)
           and TopicSubfieldPaperVolume (volume/topic/{subfield}/{quarter}). The ontology must declare both classes.
GraphML paper counts per concept and year are global counts (distinct papers, from edges_paper_concept), never
sums over subfield edges, which count a paper once per subfield under the all-topic definition.
"""
import gzip
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import duckdb
import networkx as nx
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KG = ROOT / "data_processed/kg"
OUT = ROOT / "kg_release"
RDF, TAB, GML = OUT / "rdf", OUT / "tabular", OUT / "graphml"
QUARTERS = [f"{y}Q{q}" for y in range(2010, 2025) for q in range(1, 5)]

B = "https://w3id.org/emerging-ai-kg/"
O = B + "ontology#"
XSD = "http://www.w3.org/2001/XMLSchema#"
RDF_TYPE = "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>"
LABEL = "<http://www.w3.org/2000/01/rdf-schema#label>"
OA = "https://openalex.org/"
WIKI = r"^https?://([a-z\-]+)\.wikipedia\.org/wiki/"


def o(name):
    return f"<{O}{name}>"


def esc(s):
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")


def lit(v, dt):
    if dt == "boolean":
        v = "true" if v else "false"
    elif dt == "double":
        v = repr(float(v))
    return f'"{esc(str(v))}"^^<{XSD}{dt}>'


def concept_iri(url):
    lang, title = url.split("://", 1)[1].split(".wikipedia.org/wiki/", 1)
    return f"<{B}concept/{lang}/{title}>"


def quarter_iri(q):
    return f"<{B}quarter/{q}>"


def short_id(*parts):
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:20]


def episode_iri(eid):
    return f"<{B}episode/{short_id(eid)}>"


# SQL versions of the IRI builders, for the large layers written by DuckDB.
SQL_CONCEPT = lambda col: f"'<{B}concept/' || regexp_replace({col}, '{WIKI}', '\\1/') || '>'"
SQL_QUARTER = lambda col: f"'<{B}quarter/' || {col} || '>'"
SQL_SUBFIELD = lambda col: f"'<{OA}subfields/' || {col} || '>'"
SQL_INT = lambda col: f"'\"' || CAST({col} AS BIGINT) || '\"^^<{XSD}integer>'"
SQL_BOOL = lambda col: f"CASE WHEN {col} THEN '\"true\"^^<{XSD}boolean>' ELSE '\"false\"^^<{XSD}boolean>' END"
SQL_ID = lambda *cols: "substr(md5(" + " || '|' || ".join(cols) + "), 1, 20)"


def write_nt(path, lines):
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        n = 0
        for s, p, v in lines:
            f.write(f"{s} {p} {v} .\n")
            n += 1
    return n


def copy_nt(con, triples_sql, path):
    """triples_sql selects one column t holding a list of N-Triples statements (NULL entries are dropped)."""
    con.execute(f"""COPY (SELECT x AS t FROM (SELECT unnest(t) AS x FROM ({triples_sql})) WHERE x IS NOT NULL)
        TO '{path.as_posix()}' (FORMAT csv, HEADER false, QUOTE '', ESCAPE '', DELIMITER '\t', COMPRESSION gzip)""")
    return con.execute(f"SELECT count(*) FROM read_csv('{path.as_posix()}', header=false, columns={{'t': 'VARCHAR'}}, delim='\t', quote='', escape='')").fetchone()[0]


def subfield_mode():
    p = KG / "schema.json"
    mode = json.loads(p.read_text()).get("subfield_mode", "primary") if p.exists() else "primary"
    assert mode in ("all", "primary"), mode
    return mode


def primary_tables():
    """(concept-subfield edges, subfield denominator) holding the primary-subfield definition."""
    if subfield_mode() == "all":
        return KG / "edges_concept_primary_subfield_quarter.parquet", KG / "denominator_primary_subfield_quarter_docs.parquet"
    return KG / "edges_concept_subfield_quarter.parquet", KG / "denominator_subfield_quarter_docs.parquet"


def openalex_hierarchy():
    """All OpenAlex subfields and fields with names and Wikidata items (OpenAlex API, cached in data_processed/kg).
    nodes_subfields covers only the 216 subfields of the burst analysis; papers also fall in 32 small ones."""
    sp, fp = KG / "openalex_subfields.csv", KG / "openalex_fields.csv"
    if not sp.exists():
        import requests
        get = lambda kind, page: requests.get(f"https://api.openalex.org/{kind}", params={"per-page": 200, "page": page}, timeout=60).json()["results"]
        qid = lambda r: (r.get("ids", {}).get("wikidata") or "").rsplit("/", 1)[-1]
        rows = [r for page in (1, 2) for r in get("subfields", page)]
        pd.DataFrame([(r["id"].rsplit("/", 1)[-1], r["display_name"], r["field"]["id"].rsplit("/", 1)[-1], qid(r)) for r in rows],
                     columns=["subfield", "name", "field", "wikidata"]).to_csv(sp, index=False)
        pd.DataFrame([(r["id"].rsplit("/", 1)[-1], r["display_name"], qid(r)) for r in get("fields", 1)],
                     columns=["field", "field_name", "wikidata"]).to_csv(fp, index=False)
    sf = pd.read_csv(sp, dtype=str, keep_default_na=False)
    fl = pd.read_csv(fp, dtype=str, keep_default_na=False)
    analysed = set(pd.read_parquet(KG / "nodes_subfields.parquet").subfield)
    sf = sf.merge(fl[["field", "field_name"]], on="field")
    sf["burst_analysed"] = sf.subfield.isin(analysed)
    assert analysed <= set(sf.subfield) and len(fl) == 26
    return sf, fl


def core_layer(con):
    """Quarters, fields, subfields, concepts, burst episodes and paper volumes."""
    cn = pd.read_parquet(KG / "nodes_concepts.parquet")
    sf, fl = openalex_hierarchy()
    ep = pd.read_parquet(KG / "nodes_burst_episodes.parquet")
    wd = pd.read_csv(KG / "concept_wikidata.csv", keep_default_na=False)
    wd = dict(zip(wd.concept, wd.wikidata))
    dq = pd.read_parquet(KG / "denominator_quarter_docs.parquet")
    ds = pd.read_parquet(primary_tables()[1])
    dt = pd.read_parquet(KG / "denominator_subfield_quarter_docs.parquet") if subfield_mode() == "all" else ds.iloc[:0]
    T = []
    for i, q in enumerate(QUARTERS):
        y, k = int(q[:4]), int(q[-1])
        end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[k]
        s = quarter_iri(q)
        T += [(s, RDF_TYPE, o("Quarter")), (s, LABEL, f'"{q}"'), (s, o("year"), lit(y, "gYear")),
              (s, o("startDate"), lit(f"{y}-{3 * k - 2:02d}-01", "date")), (s, o("endDate"), lit(f"{y}-{end}", "date"))]
        if i + 1 < len(QUARTERS):
            T.append((s, "<http://www.w3.org/2006/time#intervalMeets>", quarter_iri(QUARTERS[i + 1])))
    exact = "<http://www.w3.org/2004/02/skos/core#exactMatch>"
    for r in fl.itertuples(index=False):
        s = f"<{OA}fields/{r.field}>"
        T += [(s, RDF_TYPE, o("Field")), (s, LABEL, f'"{esc(r.field_name)}"@en')]
        if r.wikidata:
            T.append((s, exact, f"<http://www.wikidata.org/entity/{r.wikidata}>"))
    for r in sf.itertuples(index=False):
        s = f"<{OA}subfields/{r.subfield}>"
        T += [(s, RDF_TYPE, o("Subfield")), (s, LABEL, f'"{esc(r.name)}"@en'), (s, o("field"), f"<{OA}fields/{r.field}>"),
              (s, o("burstAnalysed"), lit(r.burst_analysed, "boolean"))]
        if r.wikidata:
            T.append((s, exact, f"<http://www.wikidata.org/entity/{r.wikidata}>"))

    for r in cn.itertuples(index=False):
        s = concept_iri(r.concept)
        lang = r.concept.split("://", 1)[1].split(".", 1)[0]
        T += [(s, RDF_TYPE, o("Concept")), (s, LABEL, f'"{esc(r.name)}"@{lang}'),
              (s, "<http://xmlns.com/foaf/0.1/isPrimaryTopicOf>", f"<{r.concept}>"),
              (s, o("paperCount"), lit(r.papers, "integer")), (s, o("isBursty"), lit(r.bursty, "boolean")),
              (s, o("isBurstyStrict"), lit(r.bursty_s57, "boolean")), (s, o("episodeCount"), lit(r.n_episodes, "integer")),
              (s, o("subfieldsBursting"), lit(r.n_subfields_bursting, "integer")), (s, o("fieldsBursting"), lit(r.n_fields_bursting, "integer"))]
        if wd.get(r.concept):
            T.append((s, "<http://www.w3.org/2004/02/skos/core#exactMatch>", f"<http://www.wikidata.org/entity/{wd[r.concept]}>"))
        for col, prop in (("takeoff", "takeoffQuarter"), ("first_burst", "firstBurstQuarter"), ("first_subfield_burst_start", "firstSubfieldBurstQuarter")):
            v = getattr(r, col)
            if isinstance(v, str) and v in QUARTERS:
                T.append((s, o(prop), quarter_iri(v)))
        if isinstance(r.strongest_burst, str) and "-" in r.strongest_burst:
            a, b = r.strongest_burst.split("-")
            T += [(s, o("strongestBurstStart"), quarter_iri(a)), (s, o("strongestBurstEnd"), quarter_iri(b))]
        if isinstance(r.first_subfield_burst, str) and r.first_subfield_burst:
            T.append((s, o("firstSubfieldBurst"), f"<{OA}subfields/{r.first_subfield_burst}>"))
        if pd.notna(r.ai_agreed):
            T += [(s, o("aiConcept"), lit(r.ai_agreed, "boolean")), (s, o("aiConceptEither"), lit(r.ai_union, "boolean"))]
        for col, prop in (("macd_score", "macdScore"), ("macd_6_16_7_score", "macdScoreShortSpans"), ("kl57_score", "kleinbergWeightS57"), ("kl2_score", "kleinbergWeightS2")):
            if pd.notna(getattr(r, col)):
                T.append((s, o(prop), lit(getattr(r, col), "double")))
        if r.rq2_focal:
            T += [(s, o("diffusionFocal"), lit(True, "boolean")), (s, o("diffusionType"), f'"{r.rq2_type}"')]
            for col, prop in (("rq2_fields_entered", "fieldsEntered"), ("rq2_fields_by_t8", "fieldsByT8")):
                if pd.notna(getattr(r, col)):
                    T.append((s, o(prop), lit(int(getattr(r, col)), "integer")))
            for col, prop in (("rq2_end_noncs_share", "endNonCsShare"), ("rq2_end_excess_noncs", "endExcessNonCsShare"), ("rq2_end_eff_fields", "endEffectiveFields"), ("rq2_end_rare_fields", "endRareFields"),
                              ("rq2_end_foreign_share", "endForeignShare"), ("rq2_end_majority_share", "endMajorityShare"), ("rq2_dist", "clusterDistance")):
                if pd.notna(getattr(r, col)):
                    T.append((s, o(prop), lit(getattr(r, col), "double")))
            if pd.notna(r.rq2_cluster):
                T.append((s, o("diffusionCluster"), lit(int(r.rq2_cluster), "integer")))

    method = {"kl57": o("KleinbergS57"), "kl2": o("KleinbergS2")}
    assert ep.episode_id.map(short_id).is_unique
    for r in ep.itertuples(index=False):
        s, c = episode_iri(r.episode_id), concept_iri(r.concept)
        T += [(s, RDF_TYPE, o("BurstEpisode")), (s, "<http://purl.org/dc/terms/identifier>", f'"{esc(r.episode_id)}"'),
              (s, o("concept"), c), (c, o("burstEpisode"), s),
              (s, o("scope"), o("WholeCorpus") if r.scope == "all" else f"<{OA}subfields/{r.scope}>"),
              (s, o("startQuarter"), quarter_iri(r.start)), (s, o("endQuarter"), quarter_iri(r.end)), (s, o("peakQuarter"), quarter_iri(r.peak_quarter)),
              (s, o("kleinbergWeightS57"), lit(r.kl57_weight, "double")), (s, o("kleinbergWeightS2"), lit(r.kl2_weight, "double")),
              (s, o("overlapsMacdRun"), lit(r.macd_overlap, "boolean")), (s, o("paperCount"), lit(r.papers, "integer"))]
        T += [(s, o("detectedBy"), method[m]) for m in r.methods.split("+")]

    for r in dq.itertuples(index=False):
        s = f"<{B}volume/{r.quarter}>"
        T += [(s, RDF_TYPE, o("PaperVolume")), (s, o("quarter"), quarter_iri(r.quarter)),
              (s, o("paperCount"), lit(r.n_docs, "integer")), (s, o("paperCountObserved"), lit(int(round(r.n_observed)), "integer"))]
    for r in ds.itertuples(index=False):
        s = f"<{B}volume/{r.subfield}/{r.quarter}>"
        T += [(s, RDF_TYPE, o("PaperVolume")), (s, o("quarter"), quarter_iri(r.quarter)), (s, o("subfield"), f"<{OA}subfields/{r.subfield}>"),
              (s, o("paperCount"), lit(r.n_docs, "integer")), (s, o("paperCountObserved"), lit(int(round(r.n_observed)), "integer"))]
    for r in dt.itertuples(index=False):  # all-topic subfield volumes: their own type and IRIs
        s = f"<{B}volume/topic/{r.subfield}/{r.quarter}>"
        T += [(s, RDF_TYPE, o("TopicSubfieldPaperVolume")), (s, o("quarter"), quarter_iri(r.quarter)), (s, o("subfield"), f"<{OA}subfields/{r.subfield}>"),
              (s, o("paperCount"), lit(r.n_docs, "integer")), (s, o("paperCountObserved"), lit(int(round(r.n_observed)), "integer"))]
    n = write_nt(RDF / "aikg_core.nt.gz", T)
    return n, {"concepts": len(cn), "subfields": len(sf), "episodes": len(ep), "volumes": len(dq) + len(ds), "topic_subfield_volumes": len(dt)}


def paper_layer(con):
    E = (KG / "edges_paper_concept.parquet").as_posix()
    multi = con.execute(f"SELECT count(*) FROM (SELECT doc FROM (SELECT DISTINCT doc, quarter, observed, subfield FROM '{E}') GROUP BY doc HAVING count(*) > 1)").fetchone()[0]
    assert multi == 0, f"{multi} papers with conflicting quarter or subfield"
    con.execute(f"COPY (SELECT DISTINCT doc, quarter, observed, subfield, field FROM '{E}') TO '{(TAB / 'nodes_papers.parquet').as_posix()}' (FORMAT parquet)")
    P = (TAB / "nodes_papers.parquet").as_posix()
    paper = f"'<{OA}' || doc || '>'"
    n1 = copy_nt(con, f"""SELECT [{paper} || ' {RDF_TYPE} {o("Paper")} .',
            {paper} || ' {o("quarter")} ' || {SQL_QUARTER('quarter')} || ' .',
            {paper} || ' {o("dateObserved")} ' || {SQL_BOOL('observed')} || ' .',
            {paper} || ' {o("primarySubfield")} ' || {SQL_SUBFIELD('subfield')} || ' .'] AS t FROM '{P}'""", RDF / "aikg_papers.nt.gz")
    n2 = copy_nt(con, f"SELECT [{paper} || ' {o('mentions')} ' || {SQL_CONCEPT('concept')} || ' .'] AS t FROM '{E}'", RDF / "aikg_mentions.nt.gz")
    papers = con.execute(f"SELECT count(*) FROM '{P}'").fetchone()[0]
    links = con.execute(f"SELECT count(*) FROM '{E}'").fetchone()[0]
    assert n1 == 4 * papers and n2 == links, (n1, papers, n2, links)
    return n1, n2, papers, links


def use_layer(con, topic=False):
    """ConceptSubfieldUse observations (primary subfields, IRIs use/...) or, with topic=True, ConceptTopicSubfieldUse
    observations (all-topic subfields, IRIs topic-use/...). The subfield burst flag sits on the definition the
    bursts were computed from: edges_concept_subfield_quarter."""
    if topic:
        S, kind, base, out = KG / "edges_concept_subfield_quarter.parquet", "ConceptTopicSubfieldUse", "topic-use", "aikg_concept_topic_subfield_use.nt.gz"
    else:
        S, kind, base, out = primary_tables()[0], "ConceptSubfieldUse", "use", "aikg_concept_subfield_use.nt.gz"
    S = S.as_posix()
    flagged = "subfield_bursting" in [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{S}'").fetchall()]
    assert con.execute(f"SELECT count(*) FROM '{S}' WHERE n_observed <> round(n_observed)").fetchone()[0] == 0
    s = f"'<{B}{base}/' || {SQL_ID('concept', 'subfield', 'quarter')} || '>'"
    flag = f",\n            {s} || ' {o('subfieldBursting')} ' || {SQL_BOOL('subfield_bursting')} || ' .'" if flagged else ""
    n = copy_nt(con, f"""SELECT [{s} || ' {RDF_TYPE} {o(kind)} .',
            {s} || ' {o("concept")} ' || {SQL_CONCEPT('concept')} || ' .',
            {s} || ' {o("subfield")} ' || {SQL_SUBFIELD('subfield')} || ' .',
            {s} || ' {o("quarter")} ' || {SQL_QUARTER('quarter')} || ' .',
            {s} || ' {o("paperCount")} ' || {SQL_INT('n')} || ' .',
            {s} || ' {o("paperCountObserved")} ' || {SQL_INT('n_observed')} || ' .'{flag}] AS t FROM '{S}'""", RDF / out)
    rows = con.execute(f"SELECT count(*) FROM '{S}'").fetchone()[0]
    assert n == (7 if flagged else 6) * rows, (out, n, rows)
    return n, rows


def cooc_layer(con):
    C = (KG / "edges_concept_pair_quarter.parquet").as_posix()
    assert con.execute(f"SELECT count(*) FROM '{C}' WHERE n_observed <> round(n_observed)").fetchone()[0] == 0
    s = f"'<{B}cooccurrence/' || {SQL_ID('low', 'high', 'quarter')} || '>'"
    out = {}
    for y in range(2010, 2025):
        n = copy_nt(con, f"""SELECT [{s} || ' {RDF_TYPE} {o("Cooccurrence")} .',
                {s} || ' {o("concept1")} ' || {SQL_CONCEPT('low')} || ' .',
                {s} || ' {o("concept2")} ' || {SQL_CONCEPT('high')} || ' .',
                {s} || ' {o("quarter")} ' || {SQL_QUARTER('quarter')} || ' .',
                {s} || ' {o("paperCount")} ' || {SQL_INT('n')} || ' .',
                {s} || ' {o("paperCountObserved")} ' || {SQL_INT('n_observed')} || ' .',
                CASE WHEN coburst THEN {s} || ' {o("coBurst")} "true"^^<{XSD}boolean> .' END] AS t
            FROM '{C}' WHERE quarter LIKE '{y}Q%'""", RDF / f"aikg_cooccurrence_{y}.nt.gz")
        rows, cob = con.execute(f"SELECT count(*), count(*) FILTER (WHERE coburst) FROM '{C}' WHERE quarter LIKE '{y}Q%'").fetchone()
        assert n == 6 * rows + cob, (y, n, rows, cob)
        out[y] = (n, rows)
        print(f"cooccurrence {y}: {rows:,} observations, {n:,} triples", flush=True)
    return out


def tabular(con):
    # Hard links where possible (same volume): the release then holds no second copy of the tables on disk.
    for p in KG.glob("*.parquet"):
        dst = TAB / p.name
        dst.unlink(missing_ok=True)
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy2(p, dst)
    wd = pd.read_csv(KG / "concept_wikidata.csv", keep_default_na=False)
    nodes = set(pd.read_parquet(KG / "nodes_concepts.parquet", columns=["concept"]).concept)
    wd = wd[wd.concept.isin(nodes)].copy()   # only concepts of the graph (the lookup also lists merged aliases)
    wd["iri"] = [concept_iri(u)[1:-1] for u in wd.concept]
    wd[["concept", "iri", "wikidata", "resolved_title"]].to_parquet(TAB / "concept_ids.parquet", index=False)
    sf, _ = openalex_hierarchy()
    (TAB / "nodes_subfields.parquet").unlink(missing_ok=True)   # break the hard link before writing a new file
    sf[["subfield", "name", "field", "field_name", "wikidata", "burst_analysed"]].to_parquet(TAB / "nodes_subfields.parquet", index=False)


def graphml():
    """One network per year of the 340 AI concepts (either vetting pass): edge weight = papers mentioning both."""
    con = duckdb.connect()
    nodes = pd.read_parquet(KG / "nodes_concepts.parquet")
    ai = nodes[nodes.ai_union.fillna(False).astype(bool)]
    con.register("ai", ai[["concept"]])
    wd = pd.read_csv(KG / "concept_wikidata.csv", keep_default_na=False)
    wd = dict(zip(wd.concept, wd.wikidata))
    K = KG.as_posix()
    edges = con.execute(f"""SELECT low, high, substr(quarter, 1, 4) AS year, sum(n) AS papers, sum(CASE WHEN coburst THEN 1 ELSE 0 END) AS coburst_quarters
        FROM '{K}/edges_concept_pair_quarter.parquet' WHERE low IN (SELECT concept FROM ai) AND high IN (SELECT concept FROM ai) GROUP BY ALL""").fetchdf()
    # Global concept-year paper counts: distinct papers per concept (links are unique per paper and concept), never a sum
    # over subfield edges, which counts a paper once per subfield under the all-topic definition.
    papers = con.execute(f"""SELECT concept, substr(quarter, 1, 4) AS year, count(*) AS papers FROM '{K}/edges_paper_concept.parquet'
        WHERE concept IN (SELECT concept FROM ai) GROUP BY ALL""").fetchdf()
    con.register("papers_g", papers)
    P = primary_tables()[0].as_posix()  # one row per paper and concept under the primary definition, so its sums must agree
    bad = con.execute(f"""SELECT count(*) FROM papers_g g FULL OUTER JOIN (SELECT concept, substr(quarter, 1, 4) AS year, sum(n) AS papers FROM '{P}'
        WHERE concept IN (SELECT concept FROM ai) GROUP BY ALL) p USING (concept, year) WHERE g.papers IS DISTINCT FROM p.papers""").fetchone()[0]
    assert bad == 0, f"{bad} concept-years where global paper counts differ from the primary subfield edges"
    ep = pd.read_parquet(KG / "nodes_burst_episodes.parquet")
    ep = ep[(ep.scope == "all") & ep.concept.isin(ai.concept)]
    years = [str(y) for y in range(2010, 2025)]
    files = {}
    for y in years + ["2010-2024"]:
        G = nx.Graph(name=f"AI concept co-occurrence {y}")
        sel = papers if y == "2010-2024" else papers[papers.year == y]
        pc = sel.groupby("concept").papers.sum()
        for r in ai.itertuples(index=False):
            if pc.get(r.concept, 0) == 0:
                continue
            bursting = ep[(ep.concept == r.concept) & (ep.start.str[:4] <= y[-4:]) & (ep.end.str[:4] >= y[:4])]
            G.add_node(concept_iri(r.concept)[1:-1], label=r.name, wikipedia=r.concept, wikidata=wd.get(r.concept, ""),
                       papers=int(pc[r.concept]), bursting=bool(len(bursting)), ai_both_passes=bool(r.ai_agreed),
                       first_burst=r.first_burst if isinstance(r.first_burst, str) else "", diffusion_type=r.rq2_type if isinstance(r.rq2_type, str) else "")
        sel = edges if y == "2010-2024" else edges[edges.year == y]
        sel = sel.groupby(["low", "high"], as_index=False)[["papers", "coburst_quarters"]].sum()
        for r in sel.itertuples(index=False):
            a, b = concept_iri(r.low)[1:-1], concept_iri(r.high)[1:-1]
            if a in G and b in G:
                G.add_edge(a, b, weight=int(r.papers), coburst_quarters=int(r.coburst_quarters))
        path = GML / f"ai_concepts_{y}.graphml"
        nx.write_graphml(G, path)
        files[y] = (G.number_of_nodes(), G.number_of_edges())
    return files


def void(stats):
    """VoID/DCAT description of the dataset and its layers with triple counts."""
    lines = ["@prefix void: <http://rdfs.org/ns/void#> .", "@prefix dcterms: <http://purl.org/dc/terms/> .", "@prefix dcat: <http://www.w3.org/ns/dcat#> .",
             "@prefix prov: <http://www.w3.org/ns/prov#> .", "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", "",
             f"<{B}dataset> a void:Dataset, dcat:Dataset ;",
             '    dcterms:title "Emerging AI Concepts Knowledge Graph (OpenAlex, 2010-2024)"@en ;',
             '    dcterms:description "Temporal knowledge graph of Wikipedia-grounded concepts in 3.97 million AI-tagged OpenAlex papers: mentions, quarterly co-occurrence, use in OpenAlex subfields, and Kleinberg burst episodes."@en ;',
             '    dcterms:creator "Inna Novalija", "Oleksandra Topal", "Janez Brank", "Jan Šturm", "Dumitru Roman" ;',
             "    dcterms:license <https://creativecommons.org/licenses/by/4.0/> ;",
             '    dcterms:temporal "2010-01-01/2024-12-31" ;',
             "    prov:wasDerivedFrom <https://openalex.org/> , <https://wikifier.org/> ;",
             f"    void:vocabulary <{O[:-1]}>, <http://www.w3.org/2004/02/skos/core#>, <https://schema.org/>, <http://www.w3.org/2006/time#>, <http://xmlns.com/foaf/0.1/>, <http://purl.org/dc/terms/> ;",
             f"    void:uriSpace \"{B}\" ;",
             f"    void:triples {sum(v for v in stats.values())} ;",
             "    void:subset " + ", ".join(f"<{B}dataset/{k}>" for k in stats) + " ."]
    for k, v in stats.items():
        lines += ["", f"<{B}dataset/{k}> a void:Dataset ;", f"    void:triples {v} ;", f'    void:dataDump <aikg_{k}.nt.gz> .']
    lines += ["", f"<{B}dataset> void:linkset <{B}dataset/wikidata-links> .",
              f"<{B}dataset/wikidata-links> a void:Linkset ; void:linkPredicate <http://www.w3.org/2004/02/skos/core#exactMatch> ;",
              "    void:objectsTarget <http://www.wikidata.org/> ."]
    (RDF / "aikg_void.ttl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def sample(con):
    """aikg_sample_2023Q2.ttl: the paper's worked example (ChatGPT and Large language model in 2023Q2, Health Informatics) as Turtle."""
    import rdflib
    chat, llm = "http://en.wikipedia.org/wiki/ChatGPT", "http://en.wikipedia.org/wiki/Large_language_model"
    E = (KG / "edges_paper_concept.parquet").as_posix()
    doc = con.execute(f"""SELECT doc FROM '{E}' WHERE quarter = '2023Q2' AND subfield = '2718' AND observed
        AND doc IN (SELECT doc FROM '{E}' WHERE concept = '{chat}') AND doc IN (SELECT doc FROM '{E}' WHERE concept = '{llm}')
        ORDER BY doc LIMIT 1""").fetchone()[0]
    ep = pd.read_parquet(KG / "nodes_burst_episodes.parquet")
    ep = ep[ep.concept.isin([chat, llm]) & ep.scope.isin(["all", "2718"])]
    lo, hi = sorted([chat, llm])
    subjects = {concept_iri(chat), concept_iri(llm), quarter_iri("2023Q2"), f"<{OA}subfields/2718>", f"<{OA}fields/27>",
                f"<{OA}{doc}>", f"<{B}cooccurrence/{short_id(lo, hi, '2023Q2')}>", f"<{B}use/{short_id(chat, '2718', '2023Q2')}>",
                f"<{B}use/{short_id(llm, '2718', '2023Q2')}>", f"<{B}volume/2718/2023Q2>"} | {episode_iri(e) for e in ep.episode_id}
    keep = []
    for name in ("core", "papers", "mentions", "concept_subfield_use", "cooccurrence_2023"):
        with gzip.open(RDF / f"aikg_{name}.nt.gz", "rt", encoding="utf-8") as f:
            for line in f:
                s, p, _ = line.split(" ", 2)
                if s in subjects and not (p == o("burstEpisode") and line.split(" ", 2)[2].rstrip(" .\n") not in subjects):
                    keep.append(line)
    g = rdflib.Graph()
    g.parse(data="".join(keep), format="nt")
    for k, v in {"aikg": O, "concept": B + "concept/en/", "quarter": B + "quarter/", "episode": B + "episode/", "obs": B,
                 "oa": OA, "skos": "http://www.w3.org/2004/02/skos/core#", "foaf": "http://xmlns.com/foaf/0.1/",
                 "dcterms": "http://purl.org/dc/terms/", "time": "http://www.w3.org/2006/time#", "wd": "http://www.wikidata.org/entity/"}.items():
        g.bind(k, v, override=True)
    head = (f"# Excerpt of the Emerging AI Concepts Knowledge Graph: ChatGPT and Large language model in 2023Q2,\n"
            f"# their co-occurrence, their use in Health Informatics (OpenAlex subfield 2718), their burst episodes\n"
            f"# (whole corpus and Health Informatics), and one paper ({doc}) that mentions both. {len(g)} triples.\n\n")
    (OUT / "examples" / "aikg_sample_2023Q2.ttl").write_text(head + g.serialize(format="turtle"), encoding="utf-8")
    return len(g)


def package(con):
    """Zips for Zenodo (which stores files flat), schema.json for the tables, and the sample excerpt."""
    import zipfile
    n = sample(con)
    print("sample triples", n)
    with zipfile.ZipFile(OUT / "aikg_graphml.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(GML.glob("*.graphml")):
            z.write(p, p.name)
    with zipfile.ZipFile(OUT / "aikg_queries_examples.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((OUT / "queries").glob("*.rq")) + sorted((OUT / "examples").glob("*")):
            z.write(p, p.name)
    schema = {p.name: {"rows": con.execute(f"SELECT count(*) FROM '{p.as_posix()}'").fetchone()[0],
                       "columns": [r[0] + " " + r[1] for r in con.execute(f"DESCRIBE SELECT * FROM '{p.as_posix()}'").fetchall()]}
              for p in sorted(TAB.glob("*.parquet"))}
    (TAB / "schema.json").write_text(json.dumps(schema, indent=1))


UPLOAD = ["README.md", "LICENSE.txt", "CITATION.cff", "aikg_model.png", "aikg_graphml.zip", "aikg_queries_examples.zip",
          "aikg_link_quality_ai_concepts.csv", "aikg_link_precision_by_rank.csv"]   # the last two: link_validation/code/release_tables.py


def md5sums():
    rows = []
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and (p.parent in (RDF, TAB) or (p.parent == OUT and p.name in UPLOAD)):
            h = hashlib.md5()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
            rows.append(f"{h.hexdigest()}  {p.name}")   # Zenodo stores files flat; all names are unique
    with open(OUT / "MD5SUMS.txt", "w", encoding="utf-8", newline="\n") as f:   # Unix line endings: md5sum -c works everywhere
        f.write("\n".join(rows) + "\n")


def main():
    only = set(sys.argv[1:])
    for d in (RDF, TAB, GML):
        d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads TO 8")
    con.execute("SET preserve_insertion_order = false")
    stats_path = OUT / "release_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    if not only or "core" in only:
        n, counts = core_layer(con)
        stats["core"] = {"triples": n, **counts}
        print("core", stats["core"], flush=True)
    if not only or "tabular" in only:
        tabular(con)
    if not only or "papers" in only:
        n1, n2, papers, links = paper_layer(con)
        stats["papers"] = {"triples": n1, "papers": papers}
        stats["mentions"] = {"triples": n2, "links": links}
        print("papers", stats["papers"], "mentions", stats["mentions"], flush=True)
    if not only or "use" in only:
        n, rows = use_layer(con)
        stats["concept_subfield_use"] = {"triples": n, "observations": rows}
        print("use", stats["concept_subfield_use"], flush=True)
        if subfield_mode() == "all":
            n, rows = use_layer(con, topic=True)
            stats["concept_topic_subfield_use"] = {"triples": n, "observations": rows}
            print("topic use", stats["concept_topic_subfield_use"], flush=True)
        else:
            (RDF / "aikg_concept_topic_subfield_use.nt.gz").unlink(missing_ok=True)
            stats.pop("concept_topic_subfield_use", None)
    if not only or "cooc" in only:
        for y, (n, rows) in cooc_layer(con).items():
            stats[f"cooccurrence_{y}"] = {"triples": n, "observations": rows}
    if not only or "graphml" in only:
        stats["graphml"] = {y: {"nodes": a, "edges": b} for y, (a, b) in graphml().items()}
        print("graphml", stats["graphml"], flush=True)
    stats_path.write_text(json.dumps(stats, indent=1))
    if not only or "package" in only:
        package(con)
    void({k: v["triples"] for k, v in stats.items() if isinstance(v, dict) and "triples" in v})
    md5sums()
    print("done")


if __name__ == "__main__":
    main()
