---
license: apache-2.0
pretty_name: Single-Cell Perturbation & Drug Combination Knowledge Graph (cell-kg)
tags:
  - knowledge-graph
  - samyama
  - property-graph
  - single-cell
  - perturbation
  - cellgemma
  - drug-discovery
  - oncology
  - immunology
language:
  - en
size_categories:
  - 1K<n<10K
---

# Dataset Card for `cell-kg`

**Closed-loop single-cell perturbation & drug-combination knowledge graph pairing [Samyama Graph](https://github.com/samyama-ai/samyama-graph) (`Apache-2.0`) with Google DeepMind's [CellGemma](https://huggingface.co/google/cellgemma-e4b) (`google/cellgemma-e4b`, `Apache-2.0`).**

> Part of the **Samyama** ecosystem. Unlike clinical KGs that must strip drugs or adverse events due to DrugBank or MedDRA licensing, **`cell-kg` is 100% redistributable end-to-end** — both `.sgsnap` snapshots (`cell-kg-base.sgsnap` and `cell-kg-perturbed.sgsnap`) are cleared for academic and commercial redistribution.

---

## Multi-Layer Provenance Split (`TRUST-05`)

`cell-kg` strictly separates experimental/clinical public biology (`provenance = "public-primary"`) from model-generated *in silico* perturbation predictions (`_generated = true`, `provenance = "in-silico-cellgemma"`):

| Snapshot | Layer | Nodes | Edges | 64d HNSW Vectors | `_generated` Artifacts | Size |
|---|---|---:|---:|---:|---:|---:|
| `data/snapshots/cell-kg-base.sgsnap` | `public-primary` (curated biology + measured control single-cell profiles only) | **1,772** | **8,622** | **55** | **0** | 223 KB |
| `data/snapshots/cell-kg-perturbed.sgsnap` | `public-primary` + `in-silico-cellgemma` (`39` Colab GPU `CellGemma E4B` runs) | **1,811** (`1,772` primary + `39` `_generated`) | **8,916** (`8,622` primary + `294` `_generated`) | **55** | **39 nodes / 294 edges** | 228 KB |

Any OpenCypher query can isolate pure wet-lab/clinical ground truth with a single predicate:

```cypher
MATCH (a)-[r]->(b)
WHERE r._generated IS NULL
RETURN count(r);
```

---

## Graph Breakdown by Entity & Edge Type

### Node Labels (9)

| Label | Provenance | Count | Primary Sources |
|---|---|---:|---|
| `Gene` | `public-primary` | 623 | HGNC (`CC0-1.0`), Open Targets v4 (`CC0-1.0`), `google/cellgemma-e4b` `kg_sentences.json` (`Apache-2.0`) |
| `Drug` | `public-primary` | 349 | Open Targets v4 (`CC0-1.0`) + NCBI PubChem canonical SMILES (`US Public Domain`) |
| `Pathway` | `public-primary` | 249 | Reactome (`CC0-1.0`) |
| `Disease` | `public-primary` | 242 | Open Targets v4 `EFO`/`MONDO` (`CC0-1.0`) |
| `GOTerm` | `public-primary` | 220 | Gene Ontology (`CC-BY-4.0`) |
| `CellState` | `public-primary` | 55 | `google/cellgemma-e4b` `controls_sample.json` (`Apache-2.0`, `tahoe` + `k562` + healthy bystander reference baselines) |
| `AdverseEvent` | `public-primary` | 22 | NCI CTCAE v5.0 (`US Public Domain`, `SOC` + term hierarchy) |
| `CellType` | `public-primary` | 12 | OBO Cell Ontology `CL` (`CC-BY-4.0`) |
| `PerturbationRun` | `in-silico-cellgemma` (`_generated = true`) | 39 | Live `google/cellgemma-e4b` + `ExpressionDecoder` GPU runs across `tahoe`, `rpe1`, `k562`, and `parse` |

### Edge Types (16)

- **Public-Primary (`8,622` edges):** `FUNCTIONAL_INTERACTS` (`5,193`), `BASELINE_EXPRESSES` (`1,113`), `INDICATED_FOR` (`858`), `ANNOTATED_WITH` (`480`), `TARGETS` (`433`), `PARTICIPATES_IN` (`380`), `HAS_ADVERSE_EVENT` (`78`), `HAS_CELL_TYPE` (`55`), `SUBCLASS_OF` (`21`), `IS_A` (`11`).
- **CellGemma In-Silico (`294` edges, `_generated = true`):** `UPREGULATES` (`124`), `DOWNREGULATES` (`92`), `APPLIED_TO` (`39`), `DRIVES` (`33`), `KNOCKS_DOWN` (`4`), `SIGNAL_DRIVES` (`2`).

### Native Spatial & Ontology Descriptors

- **`samyama.structure/1` (`single_cell_manifold_3d`):** 3D transcriptomic PCA coordinates (`umap_x`, `umap_y`, `umap_z`) on `:CellState` grouped by `lineage` (`isometric_25d` preset), plus post-perturbation coordinates (`post_umap_x`, `post_umap_y`, `post_umap_z`) on `:PerturbationRun`.
- **Ontology-Enriched Hierarchies (`OEH`):** `cell_lineage_hierarchy` (`IS_A` over `CL`) and `adverse_event_hierarchy` (`SUBCLASS_OF` over `CTCAE v5.0` with `severity_weight` roll-ups).

---

## Licensing & Upstream Attribution

All code in this repository is licensed under **Apache-2.0** ([`LICENSE`](LICENSE)). Upstream data terms and attributions are audited in [`DATA-LICENSES.md`](DATA-LICENSES.md):

- **Excluded by design:** DrugBank, standalone ChEMBL (`CC-BY-SA-3.0`), CARD, WHO GHO (`CC BY-NC-SA`), and MedDRA.
- **Included (`100%` redistributable):** `google/cellgemma-e4b` (`Apache-2.0`), Open Targets v4 (`CC0-1.0`), Reactome (`CC0-1.0`), HGNC (`CC0-1.0`), NCBI PubChem (`US Public Domain`), NCI CTCAE v5.0 (`US Public Domain`), OBO Cell Ontology (`CC-BY-4.0`), and Gene Ontology (`CC-BY-4.0`).

---

## Known Limitations & Scientific Guardrails

1. **Assay-specific Stage-2 decoders:** `CellGemma`'s `ExpressionDecoder` MLPs (`tahoe`, `rpe1`, `k562`, `parse`) are trained per single-cell assay/cell-line context and should not be extrapolated across mismatched sequencing platforms without re-fitting.
2. **mRNA $\neq$ surface protein density:** Transcriptional upregulation (`lfc > 0`) is a prioritization signal for antigen-sensitizing primers (e.g., ADC or CAR-T target priming), not a substitute for wet-lab flow cytometry, glycosylation profiling, or membrane trafficking validation.
3. **Zero PII:** `cell-kg` contains only public molecular identifiers, pathway ontologies, de-identified cell-line transcriptomic profiles, and organ-level CTCAE terms — zero patient records or personal data.

---

## Citation

See [`CITATION.cff`](CITATION.cff) for machine-readable metadata (`CFF 1.2.0`).

```bibtex
@misc{cell_kg_2026,
  title        = {cell-kg: Closed-Loop Single-Cell Perturbation & Drug Combination Knowledge Graph},
  author       = {Samyama AI},
  year         = {2026},
  howpublished = {\url{https://github.com/samyama-ai/cell-kg}}
}
```
