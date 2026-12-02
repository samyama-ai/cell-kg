"""Spec-compliant .sgsnap v2 writer & loader for SamyamaClient.embedded() and HTTP."""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sgsnap(
    out_path: Path,
    tenant: str,
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    hierarchies: list[dict[str, Any]] | None = None,
    structures: list[dict[str, Any]] | None = None,
    queries_file: Path | None = None,
    samyama_version: str = "1.17.0",
) -> dict[str, Any]:
    """Write a gzip-compressed JSONL .sgsnap v2 file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = sorted({lbl for n in nodes for lbl in n["labels"]})
    edge_types = sorted({e["type"] for e in edges})

    header: dict[str, Any] = {
        "format": "sgsnap",
        "version": 2,
        "tenant": tenant,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "labels": labels,
        "edge_types": edge_types,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "samyama_version": samyama_version,
    }
    if queries_file and queries_file.exists():
        header["queries"] = {
            "file": queries_file.name,
            "sha256": sha256_file(queries_file),
        }
    if structures:
        header["structures"] = structures

    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        gz.write(json.dumps(header, separators=(",", ":")) + "\n")
        for h in hierarchies or []:
            rec = {"t": "h", **h}
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
        for n in nodes:
            rec = {
                "t": "n",
                "id": int(n["id"]),
                "labels": n["labels"],
                "props": n["props"],
            }
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
        for e in edges:
            rec = {
                "t": "e",
                "id": int(e["id"]),
                "src": int(e["src"]),
                "tgt": int(e["tgt"]),
                "type": e["type"],
                "props": e.get("props", {}),
            }
            gz.write(json.dumps(rec, separators=(",", ":")) + "\n")

    return {
        "path": str(out_path),
        "sha256": sha256_file(out_path),
        "bytes": out_path.stat().st_size,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "labels": labels,
        "edge_types": edge_types,
    }


def _cypher_lit(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val != val:
            return "0.0"
        return repr(round(val, 6))
    if isinstance(val, str):
        esc = val.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "")
        return f'"{esc}"'
    if isinstance(val, list):
        return "[" + ", ".join(_cypher_lit(x) for x in val) + "]"
    return _cypher_lit(json.dumps(val))


def load_sgsnap_into_embedded(
    client: Any,
    snap_path: Path,
    graph: str = "default",
    skip_props: tuple[str, ...] = ("kg_sentence", "top_genes_sentence", "state_vec"),
    batch_size: int = 250,
) -> dict[str, int]:
    """Load a .sgsnap v2 file into an in-process SamyamaClient.embedded() store."""
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    vectors: list[tuple[str, str, int, list[float]]] = []

    with gzip.open(snap_path, "rt", encoding="utf-8") as gz:
        for idx, line in enumerate(gz):
            if idx == 0:
                continue
            obj = json.loads(line)
            t = obj.get("t")
            if t == "n":
                nodes.append(obj)
            elif t == "e":
                edges.append(obj)

    snap_to_internal: dict[int, int] = {}
    snap_to_label: dict[int, str] = {}
    all_labels: set[str] = set()
    for n in nodes:
        if n["labels"]:
            snap_to_label[int(n["id"])] = n["labels"][0]
            all_labels.update(n["labels"])

    for lbl in sorted(all_labels):
        try:
            client.query(f"CREATE INDEX ON :{lbl}(_snap_id)", graph)
        except Exception:
            pass

    for start in range(0, len(nodes), batch_size):
        chunk = nodes[start : start + batch_size]
        stmts: list[str] = []
        for i, n in enumerate(chunk):
            lbls = ":" + ":".join(n["labels"]) if n["labels"] else ""
            props = {k: v for k, v in n["props"].items() if k not in skip_props and v is not None}
            props["_snap_id"] = int(n["id"])
            prop_str = ", ".join(f"{k}: {_cypher_lit(v)}" for k, v in props.items())
            stmts.append(f"CREATE (n{i}{lbls} {{{prop_str}}})")
        client.query("\n".join(stmts), graph)

    res = client.query("MATCH (n) RETURN id(n) AS nid, n._snap_id AS sid", graph)
    rows = res.records() if callable(res.records) else res.records
    cols = list(getattr(res, "columns", []))
    for row in rows:
        if isinstance(row, dict):
            sid, nid = row.get("sid"), row.get("nid")
        else:
            sid = row[cols.index("sid")] if "sid" in cols else row[1]
            nid = row[cols.index("nid")] if "nid" in cols else row[0]
        if sid is not None and nid is not None:
            snap_to_internal[int(sid)] = int(nid)

    # Index 64d state vectors if present on CellState nodes
    vec_dims: dict[tuple[str, str], int] = {}
    for n in nodes:
        sv = n["props"].get("state_vec")
        if isinstance(sv, list) and sv and "CellState" in n["labels"]:
            key = ("CellState", "state_vec")
            vec_dims[key] = len(sv)
            internal_id = snap_to_internal.get(int(n["id"]))
            if internal_id is not None:
                vectors.append(("CellState", "state_vec", internal_id, [float(x) for x in sv]))

    for (lbl, prop), dims in vec_dims.items():
        try:
            client.create_vector_index(lbl, prop, dims, "cosine")
        except Exception:
            pass
    for lbl, prop, nid, vec in vectors:
        try:
            client.add_vector(lbl, prop, nid, vec)
        except Exception:
            pass

    # Group edges by (src_label, etype, tgt_label) for indexed O(log N) batched UNWIND!
    by_sig: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for e in edges:
        sl = snap_to_label.get(int(e["src"]), "")
        tl = snap_to_label.get(int(e["tgt"]), "")
        by_sig.setdefault((sl, e["type"], tl), []).append(e)

    edge_batch = 350
    for (sl, etype, tl), elist in by_sig.items():
        prop_keys = sorted({k for e in elist for k, v in (e.get("props") or {}).items() if v is not None})
        s_lbl = f":{sl}" if sl else ""
        t_lbl = f":{tl}" if tl else ""
        for start in range(0, len(elist), edge_batch):
            chunk = elist[start : start + edge_batch]
            items: list[str] = []
            for e in chunk:
                fields = [f"s: {int(e['src'])}", f"t: {int(e['tgt'])}"]
                eprops = e.get("props") or {}
                for pk in prop_keys:
                    if pk in eprops and eprops[pk] is not None:
                        fields.append(f"{pk}: {_cypher_lit(eprops[pk])}")
                items.append("{" + ", ".join(fields) + "}")
            p_assign = " {" + ", ".join(f"{pk}: r.{pk}" for pk in prop_keys) + "}" if prop_keys else ""
            q = (
                f"UNWIND [{', '.join(items)}] AS r "
                f"MATCH (a{s_lbl} {{_snap_id: r.s}}), (b{t_lbl} {{_snap_id: r.t}}) "
                f"CREATE (a)-[:{etype}{p_assign}]->(b)"
            )
            client.query(q, graph)

    return {"nodes": len(nodes), "edges": len(edges), "vectors": len(vectors)}
