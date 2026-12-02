#!/usr/bin/env python3
"""Render high-DPI data figures from real cell-kg + CellGemma E4B perturbation outputs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SNAP_PERT = ROOT / "data" / "snapshots" / "cell-kg-perturbed.sgsnap"
PRED_JSON = ROOT / "data" / "raw" / "cellgemma_predictions.json"
FIG_DIR = ROOT / "docs" / "figures"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#475569",
        "axes.labelcolor": "#E2E8F0",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "text.color": "#F8FAFC",
        "font.size": 11,
    })

    nodes = []
    with gzip.open(SNAP_PERT, "rt", encoding="utf-8") as gz:
        header = json.loads(next(gz))
        for line in gz:
            obj = json.loads(line)
            if obj.get("t") == "n":
                nodes.append(obj)

    preds = json.loads(PRED_JSON.read_text(encoding="utf-8"))
    runs = preds["runs"]

    # --- Figure 1: Multi-Layer Node Breakdown (Public Primary vs CellGemma _generated) ---
    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=180)
    by_lbl_pub: dict[str, int] = {}
    by_lbl_gen: dict[str, int] = {}
    for n in nodes:
        lbl = n["labels"][0]
        if n["props"].get("_generated"):
            by_lbl_gen[lbl] = by_lbl_gen.get(lbl, 0) + 1
        else:
            by_lbl_pub[lbl] = by_lbl_pub.get(lbl, 0) + 1
    labels_sorted = sorted(set(by_lbl_pub) | set(by_lbl_gen), key=lambda k: by_lbl_pub.get(k, 0) + by_lbl_gen.get(k, 0))
    y = np.arange(len(labels_sorted))
    pub_vals = [by_lbl_pub.get(k, 0) for k in labels_sorted]
    gen_vals = [by_lbl_gen.get(k, 0) for k in labels_sorted]
    ax.barh(y, pub_vals, color="#38BDF8", label="Public-Primary Biology (CC0 / CC-BY-4.0 / Apache-2.0)")
    ax.barh(y, gen_vals, left=pub_vals, color="#A855F7", label="CellGemma E4B In-Silico (_generated = true, TRUST-05)")
    ax.set_yticks(y)
    ax.set_yticklabels(labels_sorted, fontweight="bold")
    ax.set_xlabel("Node Count in cell-kg-perturbed.sgsnap")
    ax.set_title(f"cell-kg Multi-Layer Provenance ({header['node_count']:,} Nodes · {header['edge_count']:,} Edges)", fontsize=13, fontweight="bold", pad=12)
    for i, (pv, gv) in enumerate(zip(pub_vals, gen_vals)):
        ax.text(pv + gv + max(header["node_count"] * 0.008, 4), i, f"{pv + gv:,}", va="center", fontsize=9.5, color="#E2E8F0")
    ax.legend(loc="lower right", facecolor="#0F172A", edgecolor="#475569")
    ax.set_xlim(0, max(p + g for p, g in zip(pub_vals, gen_vals)) * 1.16)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_provenance_layers.png", dpi=180)
    plt.close(fig)

    # --- Figure 2: 3D Single-Cell Transcriptomic PCA Manifold & Perturbation Shifts ---
    fig = plt.figure(figsize=(9.5, 6.0), dpi=180)
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.set_facecolor("#0F172A")
    cell_coords: dict[str, tuple[float, float, float]] = {}
    groups: dict[str, list[tuple[float, float, float]]] = {}
    palette = {
        "Solid-Tumor Carcinoma": "#F59E0B",
        "Hematologic Neoplasm (K562)": "#EF4444",
        "Normal Epithelial Bystander (RPE1)": "#10B981",
        "Hepatocyte Metabolic Reference": "#06B6D4",
        "Primary Human Immune PBMC": "#3B82F6",
    }
    for n in nodes:
        if "CellState" in n["labels"]:
            p = n["props"]
            xyz = (float(p["umap_x"]), float(p["umap_y"]), float(p["umap_z"]))
            cell_coords[p["cell_id"]] = xyz
            groups.setdefault(p["lineage"], []).append(xyz)

    for lin, pts in groups.items():
        arr = np.array(pts)
        ax3.scatter(arr[:, 0], arr[:, 1], arr[:, 2], s=58, alpha=0.9, c=palette.get(lin, "#94A3B8"), label=lin, edgecolors="white", linewidths=0.4)

    # Plot post-perturbation trajectories from CellGemma runs
    shown_traj = 0
    for r in runs:
        cid = r["cell_id"]
        if cid in cell_coords and shown_traj < 18:
            x0, y0, z0 = cell_coords[cid]
            x1, y1, z1 = float(r["post_umap_x"]), float(r["post_umap_y"]), float(r["post_umap_z"])
            ax3.plot([x0, x1], [y0, y1], [z0, z1], color="#C084FC", alpha=0.65, linewidth=1.3)
            ax3.scatter([x1], [y1], [z1], s=32, c="#E879F9", marker="^")
            shown_traj += 1

    ax3.set_xlabel("Transcriptomic PC1")
    ax3.set_ylabel("Transcriptomic PC2")
    ax3.set_zlabel("Transcriptomic PC3")
    ax3.set_title("3D Single-Cell Manifold (samyama.structure/1) & CellGemma Perturbation Trajectories", fontsize=12, fontweight="bold", pad=10)
    ax3.legend(loc="upper left", fontsize=8.5, facecolor="#1E293B", edgecolor="#475569")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_manifold_3d_shift.png", dpi=180)
    plt.close(fig)

    # --- Figure 3: Paired Tumor vs Healthy Epithelial Bystander Selectivity ---
    drug_tumor: dict[str, list[int]] = {}
    drug_healthy: dict[str, list[int]] = {}
    for r in runs:
        if r["intervention_kind"] == "small_molecule":
            nm = r["intervention_name"]
            if r["decoder_used"] == "tahoe":
                drug_tumor.setdefault(nm, []).append(int(r["up_count"]))
            elif r["decoder_used"] == "rpe1":
                drug_healthy.setdefault(nm, []).append(int(r["up_count"]))

    drugs = sorted(set(drug_tumor) & set(drug_healthy), key=lambda d: np.mean(drug_tumor[d]) - np.mean(drug_healthy[d]))
    if drugs:
        fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=180)
        y = np.arange(len(drugs))
        h = 0.37
        t_means = [float(np.mean(drug_tumor[d])) for d in drugs]
        r_means = [float(np.mean(drug_healthy[d])) for d in drugs]
        ax.barh(y + h / 2, t_means, height=h, color="#F97316", label="Solid-Tumor Carcinoma (Tahoe) Upregulated Residual DEGs")
        ax.barh(y - h / 2, r_means, height=h, color="#10B981", label="Healthy Epithelial Bystander (RPE1) Upregulated Residual DEGs")
        ax.set_yticks(y)
        ax.set_yticklabels(drugs, fontweight="bold")
        ax.set_xlabel("CellGemma Predicted Upregulated Residual Gene Count (+GENE)")
        ax.set_title("Paired Tumor vs. Healthy Bystander Transcriptional Selectivity (CellGemma E4B)", fontsize=12.5, fontweight="bold", pad=12)
        ax.legend(loc="lower right", facecolor="#0F172A", edgecolor="#475569", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig3_tumor_vs_bystander.png", dpi=180)
        plt.close(fig)

    print(f"[Figures] Rendered 3 high-DPI charts into {FIG_DIR}")


if __name__ == "__main__":
    main()
