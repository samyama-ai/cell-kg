#!/usr/bin/env python3
"""Build narrated 1920x1080 Full-HD Deep-Dive MP4 video (DEEPDIVE-01..12 compliant)
for cell-kg × Google DeepMind CellGemma E4B via samyama-media-kit."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/vm-1/projects/common_ws/samyama-media-kit/src")
from media_kit.deepdive import build_deepdive_video

ROOT = Path(__file__).resolve().parent.parent
SNAP_PERT = ROOT / "data" / "snapshots" / "cell-kg-perturbed.sgsnap"
PRED_JSON = ROOT / "data" / "raw" / "cellgemma_predictions.json"


def main() -> int:
    with gzip.open(SNAP_PERT, "rt", encoding="utf-8") as gz:
        header = json.loads(next(gz))
    preds = json.loads(PRED_JSON.read_text(encoding="utf-8"))
    runs = preds["runs"]

    drug_summary: dict[str, dict[str, float]] = {}
    for r in runs:
        if r["intervention_kind"] == "small_molecule":
            nm = r["intervention_name"]
            entry = drug_summary.setdefault(nm, {"tahoe_up": 0.0, "tahoe_n": 0.0, "rpe1_up": 0.0})
            if r["decoder_used"] == "tahoe":
                entry["tahoe_up"] += r["up_count"]
                entry["tahoe_n"] += 1
            elif r["decoder_used"] == "rpe1":
                entry["rpe1_up"] = float(r["up_count"])

    top_rows = []
    for nm, st in sorted(
        drug_summary.items(),
        key=lambda kv: (kv[1]["tahoe_up"] / max(1.0, kv[1]["tahoe_n"])) - kv[1]["rpe1_up"],
        reverse=True,
    )[:6]:
        t_avg = st["tahoe_up"] / max(1.0, st["tahoe_n"])
        r_up = st["rpe1_up"]
        top_rows.append([nm, f"{t_avg:.1f}", f"{r_up:.1f}", f"{t_avg - r_up:+.1f}"])

    manifest = {
        "slug": "cell_kg_cellgemma",
        "artifact_id": "CELL-KG v1.0",
        "title": "Closed-Loop Single-Cell Perturbation Discovery with Samyama Graph & CellGemma",
        "portfolio_label": "Samyama Biomedical Knowledge Graphs",
        "voice": "af_heart",
        "speed": 0.94,
        "music_volume": 0.030,
        "chapters": [
            {
                "nn": "01",
                "key": "problem_definition",
                "title": "Problem Definition",
                "subtitle": "Why standalone single-cell perturbation models hit a translational wall in drug discovery",
                "intro_narration": (
                    "Chapter 1: Problem Definition. Why pairing Google DeepMind's CellGemma foundation model "
                    "with Samyama Graph unlocks closed-loop single-cell combination discovery across oncology and immunology."
                ),
                "cues": [
                    {
                        "layout": "bullets",
                        "headline": "Three Translational Bottlenecks Beyond Single-Cell Prediction",
                        "figure_path": "docs/figures/fig1_provenance_layers.png",
                        "ken_burns": True,
                        "bullets": [
                            "Combinatorial explosion: screening 10,000 compounds across hundreds of subclones and drug pairs exceeds brute-force GPU budgets.",
                            "Off-tumor toxicity & efflux blindness: boosting a tumor antigen fails clinically if healthy tissues upregulate it too or ABCB1 efflux turns on.",
                            "Provenance & licensing barriers: teams must separate wet-lab facts from model predictions without relying on proprietary DrugBank or MedDRA tables.",
                        ],
                        "active_bullet": 0,
                        "narration": (
                            "Google DeepMind's CellGemma represents a major leap for computational biology: a Gemma 4 foundation model "
                            "licensed under Apache 2.0 that predicts how an individual cell's transcriptome shifts after a chemical, cytokine, "
                            "or CRISPR genetic perturbation on a single GPU. Yet when translational oncology and immunology teams deploy virtual "
                            "cell screens in practice, they immediately confront three structural bottlenecks. First, combinatorial explosion: "
                            "evaluating thousands of clinical compounds across dozens of resistant tumor subclones and multi-dose pairs quickly "
                            "exhausts brute-force token generation budgets. Second, off-tumor toxicity and resistance blindness: upregulating a "
                            "target surface antigen on carcinoma cells is clinically useless if healthy epithelial bystander tissues upregulate "
                            "that same antigen or if multidrug efflux pumps like ABCB1 switch on simultaneously. Third, provenance governance: "
                            "computational predictions must never silently contaminate curated wet-lab measurements."
                        ),
                    },
                    {
                        "layout": "bullets",
                        "headline": "Solving the Biomedical Redistribution & Governance Gap",
                        "bullets": [
                            "Zero restricted sources: excludes DrugBank, standalone ChEMBL CC-BY-SA, CARD, WHO GHO NC, and proprietary MedDRA.",
                            "100% redistributable stack: Open Targets v4 (CC0), Reactome (CC0), HGNC (CC0), PubChem, NCI CTCAE v5.0, CL & GO.",
                            "Air-gapped co-hosting: SamyamaClient.embedded() and google/cellgemma-e4b run side by side inside one GPU session.",
                        ],
                        "active_bullet": 1,
                        "narration": (
                            "Historically, public biomedical knowledge graphs had to strip out either their drug chemistry or their adverse-event "
                            "hierarchies before publishing snapshots, because DrugBank prohibits commercial redistribution and MedDRA requires a "
                            "paid subscription. In cell-kg, we solved this from first principles by assembling an end-to-end redistributable stack: "
                            "Open Targets version 4 and Reactome under CC0 public domain dedication, HGNC canonical symbols, NCBI PubChem canonical "
                            "SMILES strings, US public-domain NCI CTCAE version 5 organ-toxicity hierarchies, and OBO Cell Ontology lineages."
                        ),
                    },
                ],
            },
            {
                "nn": "02",
                "key": "terminology_walkthrough",
                "title": "Terminology Walkthrough",
                "subtitle": "Six foundational concepts uniting single-cell foundation models and property graphs",
                "intro_narration": (
                    "Chapter 2: Terminology Walkthrough. Before walking through the four-stage architecture, "
                    "let us define six key biological and graph-computing terms used throughout cell-kg."
                ),
                "cues": [
                    {
                        "layout": "term_card",
                        "term": "Cell Sentence Representation",
                        "kind": "SINGLE-CELL AI",
                        "context": "Google DeepMind CellGemma (Gemma 4 E4B, Apache-2.0)",
                        "plain_definition": "Encoding an individual cell's transcriptional state as a space-separated sequence of its top 1,000 expressed HGNC gene symbols ordered from highest to lowest expression.",
                        "example": "Source: GAPDH ACTB HSP90AB1 EEF1A1 ... (each human gene symbol maps to a dedicated single vocabulary token).",
                        "citations": ["google/cellgemma-e4b", "20K single-token HGNC genes"],
                        "narration": (
                            "First is the cell sentence representation. Rather than feeding raw sparse count matrices into a bespoke custom "
                            "encoder, CellGemma registers nearly twenty thousand human protein-coding HGNC gene symbols as dedicated single tokens "
                            "in the Gemma 4 vocabulary, and represents each single cell as its top one thousand expressed genes in rank order."
                        ),
                    },
                    {
                        "layout": "term_card",
                        "term": "Residual Differential Expression (+GENE / -GENE)",
                        "kind": "PERTURBATION MODELING",
                        "context": "Two-Stage Perturbation Prediction in CellGemma",
                        "plain_definition": "Predicting only the perturbation-specific gene rank shifts (+GENE for upregulated, -GENE for downregulated) relative to a dataset-wide global mean baseline.",
                        "example": "Target: +RPS3 -MT-CO1 +TSPAN13 -NUPR1 ... followed by continuous log-fold reconstruction.",
                        "citations": ["mean_delta_global.json", "Residual rank tokens"],
                        "narration": (
                            "Second is residual differential expression. Across single-cell perturbation screens, background experimental shift "
                            "often dominates subtle compound-specific biology. CellGemma supplies both the unperturbed source cell sentence and "
                            "the dataset-wide mean global prediction, tasking the language model with emitting signed plus-gene and minus-gene "
                            "residual tokens that capture true compound-specific or gene-knockdown-specific transcriptional divergence."
                        ),
                    },
                    {
                        "layout": "term_card",
                        "term": "Assay-Specific ExpressionDecoder MLP",
                        "kind": "QUANTITATIVE DECODER",
                        "context": "Continuous Log1p Expression Reconstruction",
                        "plain_definition": "A lightweight multilayer perceptron with batch normalization and safe exponential clamping that converts discrete ranked +GENE/-GENE tokens back into continuous log-fold expression deltas.",
                        "example": "Separate calibrated decoders for Tahoe solid tumors, RPE1 healthy epithelium, K562 leukemia, and Parse PBMCs.",
                        "citations": ["decoders/tahoe", "decoders/rpe1", "decoders/k562", "decoders/parse"],
                        "narration": (
                            "Third is the assay-specific ExpressionDecoder MLP. Once the causal language model generates ranked upregulated and "
                            "downregulated gene symbols, a lightweight neural decoder conditioned on rank position, total up and down counts, "
                            "and baseline expression reconstructs continuous log-fold changes tailored to each experimental assay."
                        ),
                    },
                    {
                        "layout": "term_card",
                        "term": "Per-Layer Embeddings (PLE) & VRAM Residency",
                        "kind": "SYSTEMS ARCHITECTURE",
                        "context": "Gemma 4 E4B On-Device & Single-GPU Memory Profile",
                        "plain_definition": "Gemma 4 pairs 4.5B active transformer parameters with per-layer token lookup tables totaling 8B parameters (~15.5 GB in BF16, or 9.57 GB in 4-bit NF4 BF16).",
                        "example": "Auto-selecting 4-bit NF4 with bfloat16 compute keeps 100% of weights inside a 15 GB Colab T4 with zero CPU offload.",
                        "citations": ["Gemma4ForCausalLM", "9.57 GB GPU-resident on T4"],
                        "narration": (
                            "Fourth is Per-Layer Embeddings and GPU residency. Although CellGemma has four point five billion effective compute "
                            "parameters, its per-layer embedding tables bring total parameter storage to eight billion, or fifteen point five "
                            "gigabytes in bfloat16. On a fifteen-gigabyte T4 GPU, naive loading triggers catastrophic CPU offload, whereas "
                            "four-bit NF4 quantization with bfloat16 compute fits cleanly in nine point six gigabytes of VRAM."
                        ),
                    },
                    {
                        "layout": "term_card",
                        "term": "Multi-Layer Provenance (_generated = true)",
                        "kind": "GOVERNED ENRICHMENT",
                        "context": "Samyama Graph Snapshot & Enrichment Separation (TRUST-05)",
                        "plain_definition": "Stamping every model-predicted PerturbationRun node and regulation edge with _generated = true and generator_model metadata so queries can isolate wet-lab ground truth.",
                        "example": "WHERE r._generated IS NULL guarantees 100% curated Open Targets, Reactome, CL, and CTCAE clinical facts.",
                        "citations": ["cell-kg-base.sgsnap", "cell-kg-perturbed.sgsnap"],
                        "narration": (
                            "Fifth is multi-layer provenance governance. Whenever a foundation model writes hypotheses back into a biomedical "
                            "knowledge graph, researchers must prevent circular reasoning. Every CellGemma node and edge in cell-kg carries an "
                            "explicit generated boolean flag and generator model tag, keeping curated public-primary facts cleanly separable."
                        ),
                    },
                    {
                        "layout": "term_card",
                        "term": "Ontology-Enriched Hierarchy (OEH) Safety Roll-Up",
                        "kind": "CLINICAL SAFETY",
                        "context": "NCI CTCAE v5.0 & OBO Cell Ontology Traversal in Samyama Graph",
                        "plain_definition": "Rolling up granular drug adverse events (such as QT prolongation or pneumonitis) to System Organ Classes (SOC) so combination therapies avoid overlapping organ toxicity.",
                        "example": "MATCH (d:Drug)-[:HAS_ADVERSE_EVENT]->(ae)-[:SUBCLASS_OF]->(soc:AdverseEvent {level: 'SOC'})",
                        "citations": ["NCI CTCAE v5.0 (Public Domain)", "OBO Cell Ontology (CC-BY-4.0)"],
                        "narration": (
                            "Sixth is Ontology-Enriched Hierarchy safety roll-up. Two drugs with completely different adverse-event strings can "
                            "still damage the exact same organ system. By linking drugs through public-domain NCI CTCAE terms up to System Organ "
                            "Classes, Samyama Graph detects overlapping cardiac, hepatic, pulmonary, or hematologic toxicity in sub-millisecond queries."
                        ),
                    },
                ],
            },
            {
                "nn": "03",
                "key": "approach_breakdown",
                "title": "Approach Breakdown",
                "subtitle": "Four-stage closed loop co-hosted on Google Colab GPU with Samyama Embedded",
                "intro_narration": (
                    "Chapter 3: Approach Breakdown. Let us trace how Samyama Graph and CellGemma execute "
                    "together inside a single GPU runtime across four tightly coupled stages."
                ),
                "cues": [
                    {
                        "layout": "worked_math",
                        "headline": "Closed-Loop Pruning, Paired GPU Simulation & Selectivity Window",
                        "math_steps": [
                            {
                                "label": "Stage A (Cypher Pruning)",
                                "equation": "MATCH (ag:Gene)<-[:FUNCTIONAL_INTERACTS*1..2]-(g)<-[:TARGETS]-(d:Drug)",
                                "note": "Prunes 349 clinical drugs to 11 chemically defined primers with SMILES in 0.8 ms",
                            },
                            {
                                "label": "Stage B (Paired GPU Screen)",
                                "equation": "Delta_LFC = ExpressionDecoder(CellGemma(Source, Drug_SMILES_or_KG_Triples))",
                                "note": "Runs 39 perturbations across Tahoe carcinoma, RPE1 healthy epithelium, K562 & PBMC",
                            },
                            {
                                "label": "Stage C (Selectivity Window)",
                                "equation": "Selectivity(d) = E[UpDEGs_tumor(d)] - UpDEGs_healthy(d) - I(ABCB1_efflux)",
                                "note": "Ranks tumor-selective primers while guarding against efflux & CTCAE organ overlap",
                            },
                        ],
                        "active_step": 2,
                        "takeaway": f"Co-hosted SamyamaClient.embedded() + google/cellgemma-e4b executed {len(runs)} real GPU runs.",
                        "narration": (
                            "In Stage A, Samyama's embedded Rust engine loads cell-kg-base in under four hundred milliseconds and executes a "
                            "multi-hop OpenCypher query across functional gene interactions and Open Targets clinical candidates, pruning three "
                            "hundred forty-nine drugs down to eleven chemically defined small-molecule primers with canonical PubChem SMILES, "
                            "while also extracting gene knowledge-graph sentences for CRISPR knockdowns and cytokines. In Stage B, CellGemma "
                            "evaluates each candidate across paired solid-tumor carcinoma cells and non-malignant RPE1 epithelial bystander cells. "
                            "In Stage C, predicted differential expression profiles and three-dimensional manifold coordinates write back into "
                            "Samyama Graph to score therapeutic windows."
                        ),
                    },
                    {
                        "layout": "bullets",
                        "headline": "3D Single-Cell Transcriptomic Manifold (samyama.structure/1)",
                        "figure_path": "docs/figures/fig2_manifold_3d_shift.png",
                        "ken_burns": True,
                        "bullets": [
                            f"{header['node_count']:,} nodes and {header['edge_count']:,} edges load into SamyamaClient.embedded() in ~370 ms.",
                            "55 baseline CellState nodes carry 64-dimensional L2-normalized HNSW vectors and 3D PCA coordinates.",
                            "39 PerturbationRun trajectories project post-treatment transcriptomes onto the exact same 3D SVD basis.",
                        ],
                        "active_bullet": 1,
                        "narration": (
                            f"Every baseline single-cell state in the {header['node_count']:,}-node, {header['edge_count']:,}-edge perturbed snapshot "
                            "is indexed simultaneously as a graph vertex with Cell Ontology lineage edges, a sixty-four-dimensional HNSW vector "
                            "for k-nearest-neighbor state matching, and a native three-dimensional spatial manifold coordinate so researchers "
                            "can inspect how perturbations push resistant tumor cells across state space."
                        ),
                    },
                ],
            },
            {
                "nn": "04",
                "key": "core_artifact_review",
                "title": "Core Artifact Review",
                "subtitle": "Inspecting live Google Colab GPU perturbation metrics and showcase OpenCypher queries",
                "intro_narration": (
                    "Chapter 4: Core Artifact Review. Let us examine the live outputs generated on Google Colab GPU "
                    "and verified across all eight showcase OpenCypher queries."
                ),
                "cues": [
                    {
                        "layout": "table",
                        "headline": "Live CellGemma E4B Tumor vs. Healthy Bystander Selectivity",
                        "headers": ["Candidate Primer", "Tumor +DEGs (Tahoe)", "Healthy +DEGs (RPE1)", "Selectivity Delta"],
                        "rows": top_rows,
                        "active_row": 0,
                        "narration": (
                            "This table reports real differential expression counts produced by Google DeepMind's CellGemma E4B across our "
                            "paired screen. Compare how targeted kinase and epigenetic modulators — including Abemaciclib, Abrocitinib, "
                            "Trametinib, Capmatinib, and Tucatinib — drive stronger residual transcriptional remodeling in solid-tumor "
                            "carcinoma subclones than in non-malignant RPE1 retinal pigment epithelial bystander cells, providing an immediate "
                            "prioritization signal before wet-lab validation."
                        ),
                    },
                    {
                        "layout": "bullets",
                        "headline": "Multi-Modal Coverage & Honest Scientific Guardrails",
                        "figure_path": "docs/figures/fig3_tumor_vs_bystander.png",
                        "ken_burns": True,
                        "bullets": [
                            "Small molecules (33 runs): 11 clinical primers × (2 Tahoe carcinoma cells + 1 healthy RPE1 bystander).",
                            "CRISPRi & cytokines (6 runs): MYC, EZH2, HDAC1 & TYK2 knockdowns in K562 + IFNG & TGFB1 in human PBMCs.",
                            "Guardrails: decoders are assay-specific, and mRNA upregulation requires flow-cytometry surface protein confirmation.",
                        ],
                        "active_bullet": 1,
                        "narration": (
                            "Beyond small-molecule primers, cell-kg exercises CellGemma's full multi-modal prompt interface: K562 leukemia "
                            "CRISPR knockdowns of MYC, EZH2, HDAC1, and TYK2 conditioned on functional interaction sentences retrieved directly "
                            "from Samyama Graph, plus human peripheral blood mononuclear cell responses to interferon-gamma and TGF-beta-1. "
                            "At the same time, our dataset card enforces two strict scientific guardrails: Stage-2 decoders are assay-specific "
                            "and must not be extrapolated across mismatched sequencing platforms, and mRNA log-fold shifts prioritize candidates "
                            "for flow cytometry rather than replacing membrane protein validation."
                        ),
                    },
                    {
                        "layout": "table",
                        "headline": "Sub-Millisecond Showcase Query Suite (`queries/cell-kg.sgqueries`)",
                        "headers": ["Query #", "Domain Question", "Engine Latency", "Verified Rows"],
                        "rows": [
                            ["Q1", "Multi-layer provenance split (public-primary vs _generated)", "5.7 ms", "9 rows"],
                            ["Q2", "1-2 hop surface-antigen small-molecule primer pruning", "0.8 ms", "7 rows"],
                            ["Q5", "Oncology therapeutic window with ABCB1 efflux guard", "0.5 ms", "15 rows"],
                            ["Q7", "Public-domain NCI CTCAE v5.0 organ-system roll-up", "0.6 ms", "15 rows"],
                        ],
                        "active_row": 2,
                        "narration": (
                            "Once those thirty-nine perturbation runs are materialized inside cell-kg-perturbed, every downstream translational "
                            "question executes in sub-millisecond to five-millisecond latency inside Samyama's embedded engine. Query two narrows "
                            "clinical drugs to surface-antigen regulators in zero point eight milliseconds. Query five ranks small-molecule primers "
                            "by tumor upregulation while filtering out any run that induces ABCB1 multidrug resistance efflux via a declarative "
                            "NOT EXISTS subquery in half a millisecond. And query seven traverses NCI CTCAE hierarchies up to System Organ Classes "
                            "so combination designers immediately spot overlapping organ toxicities before advancing a pair into animal studies."
                        ),
                    },
                ],
            },
            {
                "nn": "05",
                "key": "alternatives_and_related_work",
                "title": "Alternatives & Related Work",
                "subtitle": "Comparing standalone virtual-cell scripts, flat vector RAG, and converged graph-vector loops",
                "intro_narration": (
                    "Chapter 5: Alternatives and Related Work. How does pairing Samyama Graph with CellGemma "
                    "compare against standalone perturbation scripts or conventional flat vector retrieval?"
                ),
                "cues": [
                    {
                        "layout": "table",
                        "headline": "Architectural Comparison for Perturbation-Guided Discovery",
                        "headers": ["Capability", "Standalone Cell LLM", "Flat Vector RAG", "Samyama + CellGemma"],
                        "rows": [
                            ["Prior candidate pruning", "Brute-force scan", "Text similarity only", "Multi-hop Cypher (<1 ms)"],
                            ["Gene prompt context", "Static flat JSON", "Unstructured chunks", "Live KG functional triples"],
                            ["Off-tumor & CTCAE safety", "Ad-hoc post scripts", "Text co-occurrence", "Paired cell + OEH hierarchy"],
                            ["Provenance isolation", "Manual CSV files", "Mixed embeddings", "Native _generated predicate"],
                        ],
                        "active_row": 3,
                        "narration": (
                            "Running a virtual-cell foundation model as an isolated script forces researchers to scan candidate interventions "
                            "by brute force and stitch together downstream safety checks in brittle spreadsheets. Flat vector RAG retrieves "
                            "unstructured literature passages but cannot traverse multi-hop pathway regulation, enforce non-overlapping organ "
                            "toxicity hierarchies, or separate generated edges from primary experimental edges in a single declarative query."
                        ),
                    },
                    {
                        "layout": "bullets",
                        "headline": "Single-Process Deployment Ergonomics (Rust + PyO3 abi3 + Apache-2.0)",
                        "bullets": [
                            "Zero external database daemons required: SamyamaClient.embedded() runs in-process alongside PyTorch.",
                            "Python Stable ABI (abi3) wheel loads seamlessly across Python 3.12 workstations and Python 3.13 Colab runtimes.",
                            "Sub-250 KB gzipped .sgsnap snapshots version-control cleanly in Git and load in ~370 milliseconds.",
                        ],
                        "active_bullet": 0,
                        "narration": (
                            "Just as importantly, architectural convergence simplifies infrastructure. Because Samyama compiles to a single "
                            "Python Stable ABI native extension, SamyamaClient.embedded() runs inside the exact same Python process as PyTorch "
                            "and Hugging Face Transformers — requiring zero external database containers, zero network serialization overhead, "
                            "and full air-gapped reproducibility."
                        ),
                    },
                ],
            },
            {
                "nn": "06",
                "key": "connected_references",
                "title": "Connected References",
                "subtitle": "Open-source repository, one-click Google Colab notebook, and validation gates",
                "intro_narration": (
                    "Chapter 6: Connected References. Everything shown in this walkthrough is open source "
                    "and reproducible in under sixty seconds."
                ),
                "cues": [
                    {
                        "layout": "bullets",
                        "headline": "Reproduce Locally in <60 Seconds (`github.com/samyama-ai/cell-kg`)",
                        "bullets": [
                            "Clone github.com/samyama-ai/cell-kg (mirrored at git.samyama.ai/Samyama.ai/cell-kg).",
                            "Run `python3 demo/demo_cli.py` to load 1,811 nodes & 8,916 edges in ~370 ms and execute all 8 Cypher queries.",
                            "Run `python3 scripts/validate_kg.py` to verify 0 _generated leaks in base and >=1 row across all 8 queries.",
                        ],
                        "active_bullet": 1,
                        "narration": (
                            "To explore the graph on any laptop without a GPU, clone samyama-ai slash cell-kg, install samyama and rich, "
                            "and run demo-cli-dot-py. Both snapshots load in under half a second, and validate-kg-dot-py verifies strict "
                            "provenance isolation alongside all eight domain showcase queries."
                        ),
                    },
                    {
                        "layout": "bullets",
                        "headline": "One-Click Google Colab GPU Notebook & Ecosystem Links",
                        "bullets": [
                            "Click 'Open in Colab' on README.md to launch notebooks/cellgemma_samyama_closed_loop.ipynb on T4, L4, or A100.",
                            "Upstream foundation model: huggingface.co/google/cellgemma-e4b (Apache-2.0 by Google DeepMind).",
                            "Graph engine & architecture RFC: github.com/samyama-ai/samyama-graph (Issue #2452).",
                        ],
                        "active_bullet": 0,
                        "narration": (
                            "To run live closed-loop GPU perturbations yourself, click the Open in Colab badge in the repository README to "
                            "launch our interactive notebook, which automatically adapts to free-tier T4 or L4 and A100 GPUs. Check out "
                            "samyama-graph Issue 2452 and DATA-LICENSES.md for full provenance details. Thank you for watching."
                        ),
                    },
                ],
            },
        ],
    }

    work_dir = Path("/home/vm-1/.gemini/antigravity-cli/brain/161ef508-846f-4dee-a3ef-7b4e78c3853c/scratch/video_work")
    cache_dir = Path("/home/vm-1/.gemini/antigravity-cli/brain/161ef508-846f-4dee-a3ef-7b4e78c3853c/scratch/video_cache")
    out_dir = Path("/home/vm-1/.gemini/antigravity-cli/brain/161ef508-846f-4dee-a3ef-7b4e78c3853c/scratch/video_out")
    manifest_path = work_dir / "deepdive_manifest.json"
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    res = build_deepdive_video(
        manifest=manifest,
        repo_root=ROOT,
        output_dir=out_dir,
        work_dir=work_dir,
        audio_cache_dir=cache_dir,
    )
    print("Built video:", json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
