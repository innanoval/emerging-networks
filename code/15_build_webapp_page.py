"""Fill webapp/template.html with the exported data and write webapp/index.html."""
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent.parent


def main():
    web = ROOT / "webapp"
    embed = lambda name: (web / name).read_text(encoding="utf8").replace("</", "<\\/")
    page = (web / "template.html").read_text(encoding="utf8")
    docs = duckdb.sql(f"SELECT sum(n_docs) FROM '{(ROOT / 'data_processed/graph/quarter_docs.parquet').as_posix()}'").fetchone()[0]
    page = page.replace("__NDOCS__", f"{docs / 1e6:.2f}")
    page = page.replace("__DATA__", embed("data.json")).replace("__NET__", embed("networks.json")).replace("__RQ1__", embed("rq1.json")).replace("__BURST__", embed("bursts.json"))
    (web / "index.html").write_text(page, encoding="utf8")
    print("page bytes", len(page.encode("utf8")))


if __name__ == "__main__":
    main()
