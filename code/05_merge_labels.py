"""Merge the two labelling passes, measure agreement and write the human review list."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "results/vetting"
LABELS = {"AI", "DOMAIN", "GENERIC", "NOISE"}


def load(p):
    frames = []
    for i in range(4):
        x = pd.read_csv(V / f"labels/pass{p}_batch_{i}.tsv", sep="\t", keep_default_na=False, dtype=str, quoting=3)
        want = set(pd.read_csv(V / f"label_batches/batch_{i}.tsv", sep="\t", usecols=["id"], dtype=str, keep_default_na=False, quoting=3).id)
        got = list(x.id)
        print(f"pass{p} batch{i}: rows {len(x)} expected {len(want)} missing {len(want - set(got))} extra {sorted(set(got) - want)[:5]} dup {len(got) - len(set(got))}"
              f" bad labels {sorted(set(x.label) - LABELS)[:5]}")
        frames.append(x[x.id.isin(want)].drop_duplicates("id"))
    x = pd.concat(frames).rename(columns={"label": f"label_{p}", "maps_to": f"maps_to_{p}"})
    x["id"] = x.id.astype(int)
    return x


def main():
    pop = pd.read_csv(V / "label_population.csv", keep_default_na=False, na_values=[""])
    m = pop.merge(load("A"), on="id", how="left").merge(load("B"), on="id", how="left")
    print("population", len(m), "unlabelled", int(m.label_A.isna().sum()), int(m.label_B.isna().sum()))
    ok = m.label_A.notna() & m.label_B.notna()
    m["agree"] = m.label_A == m.label_B
    print("agreement", round(m[ok].agree.mean(), 3), "kappa", round(cohen_kappa_score(m[ok].label_A, m[ok].label_B), 3))
    a, b = m[ok].label_A == "AI", m[ok].label_B == "AI"
    print("AI vs rest: kappa", round(cohen_kappa_score(a, b), 3), "A", int(a.sum()), "B", int(b.sum()), "both", int((a & b).sum()))
    print(pd.crosstab(m.label_A, m.label_B).to_string())
    maps = m[(m.maps_to_A.fillna("") != "") | (m.maps_to_B.fillna("") != "")]
    print("mapping suggestions", len(maps), "same in both", int((maps.maps_to_A == maps.maps_to_B).sum()))
    m.to_csv(V / "labels_merged.csv", index=False, encoding="utf8")
    rev = m[(~m.agree & (a | b).reindex(m.index, fill_value=False))].sort_values("df_2010_2024", ascending=False)
    rev[["id", "name", "df_2010_2024", "onset", "ai_lift", "label_A", "label_B", "maps_to_A", "maps_to_B"]].to_csv(V / "review_ai_disagreements.csv", index=False, encoding="utf8")
    maps.sort_values("df_2010_2024", ascending=False)[["id", "name", "df_2010_2024", "onset", "label_A", "label_B", "maps_to_A", "maps_to_B"]].to_csv(V / "review_mislink_mappings.csv", index=False, encoding="utf8")
    both = m[(m.label_A == "AI") & (m.label_B == "AI")].sort_values("df_2010_2024", ascending=False)
    both[["id", "url", "name", "df_2010_2024", "onset"]].to_csv(V / "ai_concepts_agreed.csv", index=False, encoding="utf8")
    print("AI disagreements to review", len(rev))
    print("top agreed AI:", list(both.name.head(50)))
    print("top AI disagreements:", [(r["name"], r.label_A, r.label_B) for _, r in rev.head(30).iterrows()])
    print("top mappings:", [(r["name"], r.maps_to_A, r.maps_to_B) for _, r in maps.sort_values("df_2010_2024", ascending=False).head(30).iterrows()])
    for n in ["ChatGPT", "Master of Laws", "GRU (Russian Federation)", "Vintners Quality Alliance", "COVID-19", "Blockchain", "Digital twin", "Permalink", "Deep learning", "Large language model"]:
        print(n, m[m.name == n][["label_A", "label_B", "maps_to_A", "maps_to_B"]].values.tolist())


if __name__ == "__main__":
    main()
