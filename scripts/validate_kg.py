#!/usr/bin/env python3
"""Automated DoD validation gate for cell-kg snapshots and showcase Cypher queries."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import samyama
from etl.sgsnap_io import load_sgsnap_into_embedded

ROOT = Path(__file__).resolve().parent.parent
SNAP_BASE = ROOT / "data" / "snapshots" / "cell-kg-base.sgsnap"
SNAP_PERT = ROOT / "data" / "snapshots" / "cell-kg-perturbed.sgsnap"
QUERIES_FILE = ROOT / "queries" / "cell-kg.sgqueries"


def parse_showcase_queries(path: Path) -> list[tuple[str, str, str]]:
    blocks = []
    cur_title = ""
    cur_insight = ""
    cur_lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("// @query "):
            if cur_lines:
                blocks.append((cur_title, cur_insight, "\n".join(cur_lines).strip()))
                cur_lines = []
            meta = line[len("// @query ") :]
            parts = [p.strip() for p in meta.split("|", 1)]
            cur_title = parts[0]
            cur_insight = parts[1] if len(parts) > 1 else ""
        elif not line.strip().startswith("//"):
            cur_lines.append(line)
    if cur_lines and "".join(cur_lines).strip():
        blocks.append((cur_title, cur_insight, "\n".join(cur_lines).strip()))
    return blocks


def main() -> int:
    if not SNAP_BASE.exists():
        print(f"FAIL: missing {SNAP_BASE}", file=sys.stderr)
        return 1
    if not SNAP_PERT.exists():
        print(f"FAIL: missing {SNAP_PERT} (run Colab CellGemma screen + build_cell_kg.py first)", file=sys.stderr)
        return 1

    # 1. Verify base snapshot contains ZERO _generated nodes/edges
    c_base = samyama.SamyamaClient.embedded()
    st_base = load_sgsnap_into_embedded(c_base, SNAP_BASE, "default")
    gen_base = c_base.query("MATCH (n) WHERE n._generated = true RETURN count(n)", "default")
    rows_gb = gen_base.records() if callable(gen_base.records) else gen_base.records
    cnt_gb = rows_gb[0]["count(n)"] if isinstance(rows_gb[0], dict) else rows_gb[0][0]
    assert cnt_gb == 0, f"Expected 0 _generated nodes in base snapshot, got {cnt_gb}"
    print(f"[PASS] cell-kg-base.sgsnap verified ({st_base['nodes']} nodes, {st_base['edges']} edges, 0 _generated artifacts)")

    # 2. Verify perturbed snapshot & all 8 showcase queries
    c_pert = samyama.SamyamaClient.embedded()
    st_pert = load_sgsnap_into_embedded(c_pert, SNAP_PERT, "default")
    gen_pert = c_pert.query("MATCH (n:PerturbationRun) WHERE n._generated = true RETURN count(n)", "default")
    rows_gp = gen_pert.records() if callable(gen_pert.records) else gen_pert.records
    cnt_gp = rows_gp[0]["count(n)"] if isinstance(rows_gp[0], dict) else rows_gp[0][0]
    assert cnt_gp > 0, "Expected >0 _generated PerturbationRun nodes in perturbed snapshot"
    print(f"[PASS] cell-kg-perturbed.sgsnap verified ({st_pert['nodes']} nodes, {st_pert['edges']} edges, {cnt_gp} _generated PerturbationRuns)")

    queries = parse_showcase_queries(QUERIES_FILE)
    for idx, (title, _insight, cypher) in enumerate(queries, 1):
        clean_cypher = re.sub(r";\s*$", "", cypher.strip())
        res = c_pert.query(clean_cypher, "default")
        rows = res.records() if callable(res.records) else res.records
        if len(rows) < 1:
            print(f"[FAIL] Query {idx} ({title}) returned 0 rows!", file=sys.stderr)
            return 1
        print(f"[PASS] Query {idx}: {title} -> {len(rows)} rows")

    print(f"\nALL {len(queries)} SHOWCASE QUERIES & PROVENANCE GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
