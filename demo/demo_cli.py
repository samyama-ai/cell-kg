#!/usr/bin/env python3
"""Interactive Rich CLI showcase for cell-kg (Samyama Graph + Google DeepMind CellGemma)."""

from __future__ import annotations

import re
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import samyama
from etl.sgsnap_io import load_sgsnap_into_embedded
from scripts.validate_kg import parse_showcase_queries

ROOT = Path(__file__).resolve().parent.parent
SNAP_PERT = ROOT / "data" / "snapshots" / "cell-kg-perturbed.sgsnap"
QUERIES_FILE = ROOT / "queries" / "cell-kg.sgqueries"


def main() -> None:
    console = Console(width=104)
    console.print(
        Panel.fit(
            "[bold cyan]cell-kg — Closed-Loop Single-Cell Perturbation & Drug Combination Discovery[/bold cyan]\n"
            "[white]Samyama Graph (Apache-2.0) × Google DeepMind CellGemma E4B (Apache-2.0)[/white]\n"
            "[dim]Sources: Open Targets v4 (CC0) · Reactome (CC0) · HGNC · PubChem · Cell Ontology (CL) · CTCAE v5.0[/dim]",
            border_style="cyan",
        )
    )
    time.sleep(0.8)

    t0 = time.perf_counter()
    client = samyama.SamyamaClient.embedded()
    stats = load_sgsnap_into_embedded(client, SNAP_PERT, "default")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    console.print(
        f"\n[bold green]✓[/bold green] Loaded [bold]cell-kg-perturbed.sgsnap[/bold] into embedded Samyama Graph: "
        f"[bold]{stats['nodes']:,}[/bold] nodes · [bold]{stats['edges']:,}[/bold] edges · "
        f"[bold]{stats['vectors']}[/bold] 64d HNSW cell vectors in [bold yellow]{dt_ms:.0f} ms[/bold yellow]\n"
    )
    time.sleep(0.8)

    queries = parse_showcase_queries(QUERIES_FILE)
    for idx, (title, insight, cypher) in enumerate(queries, 1):
        clean_cypher = re.sub(r";\s*$", "", cypher.strip())
        q0 = time.perf_counter()
        res = client.query(clean_cypher, "default")
        q_ms = (time.perf_counter() - q0) * 1000.0
        rows = res.records() if callable(res.records) else res.records
        cols = list(getattr(res, "columns", []))
        if not cols and rows and isinstance(rows[0], dict):
            cols = list(rows[0].keys())

        tbl = Table(
            title=f"[bold cyan]{title}[/bold cyan]  [dim]({q_ms:.1f} ms · {len(rows)} rows)[/dim]",
            caption=f"[italic yellow]Insight:[/italic yellow] {insight}",
            show_lines=False,
            header_style="bold magenta",
        )
        for c in cols:
            tbl.add_column(str(c), overflow="fold")
        for r in rows[:8]:
            vals = [r.get(c) for c in cols] if isinstance(r, dict) else list(r)
            formatted = []
            for v in vals:
                if isinstance(v, float):
                    formatted.append(f"{v:.3f}")
                elif isinstance(v, list):
                    formatted.append(", ".join(str(x) for x in v[:5]))
                else:
                    formatted.append(str(v))
            tbl.add_row(*formatted)
        console.print(tbl)
        console.print()
        time.sleep(0.9)

    console.print(
        Panel(
            "[bold green]Closed-Loop Takeaway:[/bold green] Graph-prior Cypher pruning narrows thousands of compounds to "
            "clinically stage-gated candidates; [bold]CellGemma (Gemma 4 E4B)[/bold] simulates paired tumor + healthy-bystander "
            "transcriptomic shifts on a single GPU; and [bold]Samyama Graph[/bold] separates [bold]_generated[/bold] predictions "
            "from wet-lab facts while ranking therapeutic windows across antigen sensitization, efflux resistance, and CTCAE organ safety.",
            border_style="green",
        )
    )


if __name__ == "__main__":
    main()
