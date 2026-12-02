# `cell-kg`: Closed-Loop Single-Cell Perturbation & Drug Combination Knowledge Graph

**Graph-prior candidate pruning, paired tumor vs. healthy-bystander virtual perturbation screens, and therapeutic-window ranking — uniting [Samyama Graph](https://github.com/samyama-ai/samyama-graph) (`Apache-2.0`) with Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) (`google/cellgemma-e4b`, `Apache-2.0`).**

![cell-kg interactive OpenCypher showcase](demo/demo.gif)

<p>
  <a href="https://colab.research.google.com/github/samyama-ai/cell-kg/blob/main/notebooks/cellgemma_samyama_closed_loop.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-blue.svg" alt="Code License: Apache-2.0"></a>
  <a href="DATA-LICENSES.md"><img src="https://img.shields.io/badge/Data-CC0_%7C_CC--BY--4.0_%7C_Apache--2.0-success.svg" alt="Data Licenses"></a>
  <a href="https://github.com/samyama-ai/cell-kg/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Video_Walkthrough-1080p_MP4-purple.svg" alt="Full-HD Video Walkthrough"></a>
</p>

> **Watch the narrated 6-chapter Full-HD (`1920x1080`) walkthrough:** [**`cell_kg_cellgemma_deepdive.mp4` on Releases (`v1.0.0`) →**](https://github.com/samyama-ai/cell-kg/releases/tag/v1.0.0) · [Full Timed Transcript (`docs/VIDEO_TRANSCRIPT.md`)](docs/VIDEO_TRANSCRIPT.md)

---

## Why Pair Samyama Graph with CellGemma?

Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Gemma 4 E4B` + lightweight `ExpressionDecoder` MLPs) predicts how a single cell's transcriptome shifts after a **small-molecule (`SMILES` + dose)**, **CRISPR gene knockdown**, or **immune cytokine** perturbation on a single GPU.

In translational oncology, immunology, and cardiometabolic discovery, three questions surround every perturbation call:
1. **Before `CellGemma` runs (Combinatorial Pruning):** Out of thousands of compounds, which clinically stage-gated molecules sit 1–2 hops upstream of a target antigen or resistance hub, carry canonical `SMILES`, and avoid overlapping organ-system toxicities?
2. **During `CellGemma` inference (Paired Off-Tumor Guard):** Does a candidate primer selectively modulate resistant carcinoma cells (`tahoe`) *without* triggering parallel transcriptional disruption in healthy epithelial bystander cells (`rpe1`) or turning on `ABCB1` multidrug efflux?
3. **After `CellGemma` runs (Governed Provenance & Ranking):** How do teams persist *in silico* perturbation predictions (`_generated = true`) alongside curated wet-lab biology (`public-primary`) without silent data contamination?

`cell-kg` implements all four stages in a single self-contained, air-gapped `Apache-2.0` repository:

```
  [1. Curated Public Biology Layer: cell-kg-base.sgsnap (0 _generated)]
   Open Targets v4 (CC0) · Reactome (CC0) · HGNC · PubChem SMILES · CL · CTCAE v5.0
                              │
                              ▼  Stage A: Multi-hop OpenCypher pruning (<5 ms)
                     SamyamaClient.embedded()
                              │  Candidate SMILES + Gene KG sentences
                              ▼  Stage B: Co-hosted GPU inference (Colab T4 / L4 / A100)
               google/cellgemma-e4b + ExpressionDecoder
          (Paired Tahoe tumor + RPE1 healthy bystander + K562 CRISPR + PBMC cytokines)
                              │
                              ▼  Stage C: Governed write-back (_generated = true)
  [2. Enriched Layer: cell-kg-perturbed.sgsnap (1,811 nodes · 8,916 edges · 55 64d vectors)]
   Therapeutic-window ranking · ABCB1 efflux guard · CTCAE v5.0 organ-safety roll-up · 3D manifold
```

---

## Multi-Layer Snapshot Inventory (`TRUST-05`)

Both `.sgsnap` snapshots ship in [`data/snapshots/`](data/snapshots/) and load into `SamyamaClient.embedded()` in **`~370 ms`**:

| Snapshot | Provenance Scope | Nodes | Edges | 64d HNSW Vectors | `_generated` |
|---|---|---:|---:|---:|---:|
| [`cell-kg-base.sgsnap`](data/snapshots/cell-kg-base.sgsnap) | `public-primary` wet-lab/clinical facts only | **1,772** | **8,622** | **55** | **0** |
| [`cell-kg-perturbed.sgsnap`](data/snapshots/cell-kg-perturbed.sgsnap) | `public-primary` + `39` live Colab GPU `CellGemma E4B` runs | **1,811** (`1,772` + `39`) | **8,916** (`8,622` + `294`) | **55** | **39 nodes / 294 edges** |

| Layer Breakdown | 3D Single-Cell PCA Manifold & Trajectories | Paired Tumor vs. Healthy Bystander Selectivity |
|---|---|---|
| ![Provenance Layers](docs/figures/fig1_provenance_layers.png) | ![3D Single-Cell Manifold](docs/figures/fig2_manifold_3d_shift.png) | ![Tumor vs Bystander](docs/figures/fig3_tumor_vs_bystander.png) |

---

## Quick Start (`<60 Seconds` on Any Laptop — No GPU Required)

Query both snapshots immediately using Samyama's embedded Python SDK:

```bash
pip install -r requirements.txt

# 1. Run the interactive 8-query Rich CLI showcase (<1 second total load + query time)
PYTHONPATH=. python3 demo/demo_cli.py

# 2. Run the automated provenance & showcase-query validation gate
PYTHONPATH=. python3 scripts/validate_kg.py
```

### Run the Live Closed-Loop GPU Screen (Google Colab `T4` / `L4` / `A100` or Local CUDA)

Click [**Open in Colab**](https://colab.research.google.com/github/samyama-ai/cell-kg/blob/main/notebooks/cellgemma_samyama_closed_loop.ipynb) or run locally on any NVIDIA GPU (`etl/run_cellgemma_colab.py` automatically selects full `bfloat16` on `24 GB+` GPUs or `4-bit NF4 bfloat16` on `15 GB` `T4` GPUs so all `8B` total Per-Layer Embedding parameters stay 100% GPU-resident with zero CPU offload):

```bash
pip install 'transformers>=4.51.0' accelerate bitsandbytes safetensors huggingface_hub
PYTHONPATH=. python3 etl/run_cellgemma_colab.py --root . --max-new-tokens 256
PYTHONPATH=. python3 etl/build_cell_kg.py
```

---

## Example OpenCypher Queries ([`queries/cell-kg.sgqueries`](queries/cell-kg.sgqueries))

```cypher
// Stage-A Prior Pruning: clinical small molecules with SMILES 1-2 hops from oncology surface antigens
MATCH (ag:Gene {is_surface_antigen: true})<-[:FUNCTIONAL_INTERACTS*1..2]-(reg:Gene)<-[:TARGETS]-(d:Drug)
WHERE d.smiles <> ""
RETURN d.name AS candidate_primer, d.max_clinical_phase AS phase,
       count(DISTINCT ag) AS reachable_antigens, collect(DISTINCT ag.symbol) AS antigens
ORDER BY phase DESC, reachable_antigens DESC;

// Paired Tumor vs Healthy Epithelial Bystander Selectivity (CellGemma E4B)
MATCH (d:Drug)-[:DRIVES]->(rt:PerturbationRun)-[:APPLIED_TO]->(:CellState {dataset: "tahoe"})
MATCH (d)-[:DRIVES]->(rh:PerturbationRun)-[:APPLIED_TO]->(:CellState {dataset: "rpe1"})
RETURN d.name AS primer, avg(rt.up_count) AS tumor_up_degs,
       avg(rh.up_count) AS healthy_rpe1_up_degs,
       (avg(rt.up_count) - avg(rh.up_count)) AS tumor_selectivity_delta
ORDER BY tumor_selectivity_delta DESC;

// Public-Domain NCI CTCAE v5.0 Organ-Toxicity Roll-Up
MATCH (d:Drug)-[:HAS_ADVERSE_EVENT]->(ae:AdverseEvent)-[:SUBCLASS_OF]->(soc:AdverseEvent {level: "SOC"})
RETURN d.name AS drug, soc.name AS organ_system_class,
       count(DISTINCT ae) AS ae_terms, max(ae.severity_weight) AS max_severity
ORDER BY max_severity DESC, drug ASC;
```

---

## Schema Overview ([`schema/schema.yaml`](schema/schema.yaml))

- **9 Node Labels:** `Gene` (`623`), `Drug` (`349`), `Pathway` (`249`), `Disease` (`242`), `GOTerm` (`220`), `CellState` (`55`, with `64d` HNSW `state_vec` + 3D `umap_x/y/z`), `PerturbationRun` (`39`, `_generated = true`), `AdverseEvent` (`22`), `CellType` (`12`).
- **16 Edge Types:** `FUNCTIONAL_INTERACTS`, `BASELINE_EXPRESSES`, `INDICATED_FOR`, `ANNOTATED_WITH`, `TARGETS`, `PARTICIPATES_IN`, `HAS_ADVERSE_EVENT`, `HAS_CELL_TYPE`, `SUBCLASS_OF`, `IS_A`, plus `_generated` `CellGemma` edges (`UPREGULATES`, `DOWNREGULATES`, `APPLIED_TO`, `DRIVES`, `KNOCKS_DOWN`, `SIGNAL_DRIVES`).

---

## 100% Redistributable Data Stack ([`DATA-LICENSES.md`](DATA-LICENSES.md))

Restricted or viral biomedical datasets (**DrugBank**, standalone **ChEMBL `CC-BY-SA`**, **CARD**, **WHO GHO `NC`**, and **MedDRA**) are **excluded**. Every source in `cell-kg` permits open academic and commercial redistribution:

| Source | Role in `cell-kg` | License |
|---|---|---|
| [Google DeepMind `CellGemma` (`google/cellgemma-e4b`)](https://huggingface.co/google/cellgemma-e4b) | Single-cell control profiles, functional gene triples, `ExpressionDecoder`s & *in silico* runs | `Apache-2.0` |
| [Open Targets Platform v4](https://platform.opentargets.org/) | Clinical drugs, target-disease evidence, phases & warnings | `CC0-1.0` |
| [Reactome](https://reactome.org/license) | Human signaling & resistance pathways | `CC0-1.0` |
| [HGNC](https://www.genenames.org/about/license/) | Canonical gene symbols aligned with `CellGemma`'s 20K gene tokens | `CC0-1.0` |
| [NCBI PubChem](https://pubchem.ncbi.nlm.nih.gov/) | Canonical `SMILES` strings for chemical perturbation prompts | `US Public Domain` |
| [NCI CTCAE v5.0](https://ctep.cancer.gov/protocoldevelopment/electronic_applications/ctc.htm) | Hierarchical organ-system adverse-event taxonomy (`SOC -> Term`) | `US Public Domain` |
| [OBO Cell Ontology (`CL`)](https://obophenotype.github.io/cell-ontology/) | Canonical malignant & healthy bystander cell-type hierarchy | `CC-BY-4.0` |
| [Gene Ontology (`GO`)](https://geneontology.org/docs/go-citation-policy/) | Biological process & molecular function annotations | `CC-BY-4.0` |

---

## Links

- **Samyama Graph Engine:** [github.com/samyama-ai/samyama-graph](https://github.com/samyama-ai/samyama-graph) (Issue [#2452](https://github.com/samyama-ai/samyama-graph/issues/2452))
- **Google DeepMind CellGemma:** [huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b)
- **Dataset Card:** [`DATASET_CARD.md`](DATASET_CARD.md) · **License Audit:** [`DATA-LICENSES.md`](DATA-LICENSES.md) · **Citation:** [`CITATION.cff`](CITATION.cff)
