"""Check the released RDF against the ontology: every aikg term used is declared and every declared term is used,
datatype ranges match literal datatypes, subjects and objects have the declared domain/range classes,
and functional properties have at most one value per subject.

Reads aikg_core.nt.gz fully and the first N lines of every other layer (all layers share the same patterns).
"""
import gzip
import itertools
import sys
from collections import Counter, defaultdict
from pathlib import Path

import rdflib
from rdflib.namespace import OWL, RDF, RDFS

ROOT = Path(__file__).resolve().parent.parent
RDFDIR = ROOT / "kg_release/rdf"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
AIKG = "https://w3id.org/emerging-ai-kg/ontology#"
XSD = "http://www.w3.org/2001/XMLSchema#"
TYPE = str(RDF.type)


def main():
    onto = rdflib.Graph().parse(RDFDIR / "aikg_ontology.ttl")
    classes = {str(c) for c in onto.subjects(RDF.type, OWL.Class)}
    obj = {str(p) for p in onto.subjects(RDF.type, OWL.ObjectProperty)}
    dat = {str(p) for p in onto.subjects(RDF.type, OWL.DatatypeProperty)}
    func = {str(p) for p in onto.subjects(RDF.type, OWL.FunctionalProperty)}
    individuals = {str(s) for s, _, c in onto.triples((None, RDF.type, None)) if str(c) in classes}
    dom = {str(p): str(o) for p, o in onto.subject_objects(RDFS.domain)}
    rng = {str(p): str(o) for p, o in onto.subject_objects(RDFS.range)}
    sup = defaultdict(set)
    for a, b in onto.subject_objects(RDFS.subClassOf):
        sup[str(a)].add(str(b))

    def ancestors(c):
        out, todo = {c}, [c]
        while todo:
            for b in sup[todo.pop()]:
                if b not in out:
                    out.add(b)
                    todo.append(b)
        return out

    files = sorted(RDFDIR.glob("aikg_*.nt.gz"))
    types = defaultdict(set)
    for s, c in onto.subject_objects(RDF.type):
        types[str(s)].add(str(c))
    triples = []
    for f in files:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            lines = fh if f.name == "aikg_core.nt.gz" else itertools.islice(fh, N)
            g = rdflib.Graph().parse(data="".join(lines), format="nt")
        for s, p, o in g:
            triples.append((str(s), str(p), o, f.name))
            if str(p) == TYPE:
                types[str(s)].add(str(o))
        print(f"{f.name}: {len(g):,} triples parsed", flush=True)

    problems = Counter()
    used_p, used_c = set(), set()
    values = Counter()
    for s, p, o, fname in triples:
        used_p.add(p)
        if p == TYPE:
            used_c.add(str(o))
            if str(o).startswith(AIKG) and str(o) not in classes:
                problems[f"undeclared class {o}"] += 1
            continue
        if p.startswith(AIKG) and p not in obj | dat:
            problems[f"undeclared property {p}"] += 1
            continue
        if p in func:
            values[(s, p)] += 1
        if p in dat:
            if not isinstance(o, rdflib.Literal):
                problems[f"{p}: datatype property with IRI object"] += 1
            else:
                dt = str(o.datatype) if o.datatype else (str(RDF.langString) if o.language else XSD + "string")
                if p in rng and dt != rng[p]:
                    problems[f"{p}: literal {dt} but range {rng[p]}"] += 1
        if p in obj and isinstance(o, rdflib.Literal):
            problems[f"{p}: object property with literal"] += 1
        # Domain/range: only checkable where the node's type is known (core is complete; other layers sampled).
        if p in dom and types.get(s) and not any(dom[p] in ancestors(t) for t in types[s]):
            problems[f"{p}: subject typed {sorted(types[s])} outside domain {dom[p]}"] += 1
        if p in obj and p in rng and str(o) in types and not any(rng[p] in ancestors(t) for t in types[str(o)]):
            problems[f"{p}: object typed {sorted(types[str(o)])} outside range {rng[p]}"] += 1
        if p in obj and p in rng and str(o) not in types and fname in ("aikg_core.nt.gz",) and str(o).startswith("https://w3id.org/"):
            problems[f"{p}: object {o} has no type in core"] += 1
    for (s, p), n in values.items():
        if n > 1:
            problems[f"functional {p} has {n} values"] += 1
    declared = obj | dat
    unused = sorted(declared - used_p)
    unused_c = sorted(c for c in classes if c.startswith(AIKG) and c not in used_c and not any(c in sup[x] for x in used_c | individuals_types(onto)))
    print("\nproperties declared but unused:", [u.replace(AIKG, "aikg:") for u in unused])
    print("classes declared but without instances:", [u.replace(AIKG, "aikg:") for u in unused_c])
    print("non-aikg predicates used:", sorted(p for p in used_p if not p.startswith(AIKG)))
    print("\nproblems:" if problems else "\nno problems")
    for k, v in problems.most_common():
        print(f"  {v:>9,d}  {k}")


def individuals_types(onto):
    return {str(c) for c in onto.objects(None, RDF.type)}


if __name__ == "__main__":
    main()
