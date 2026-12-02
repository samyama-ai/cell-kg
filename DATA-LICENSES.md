# Data Licenses & Provenance Audit (`cell-kg`)

Every dataset, ontology, coding system, and foundation-model output included in `cell-kg` (`cell-kg-base.sgsnap` and `cell-kg-perturbed.sgsnap`) was selected so that **100% of published artifacts are freely redistributable** for both academic and commercial use without non-commercial (`NC`) or viral share-alike (`SA`) restrictions.

> **Explicit Exclusions:** Restricted or share-alike biomedical datasets — specifically **DrugBank** (commercial redistribution prohibited), **ChEMBL standalone tables** (`CC-BY-SA-3.0`), **CARD** (commercial restriction), **WHO GHO** (`CC BY-NC-SA 3.0 IGO`), and **MedDRA** (proprietary subscription) — are **excluded** from `cell-kg`.

---

## Upstream Sources & Verified Licenses

| # | Resource | Publisher | URL | License | What `cell-kg` Uses |
|---|---|---|---|---|---|
| 1 | **Google DeepMind `CellGemma` (`google/cellgemma-e4b`)** | Google DeepMind | https://huggingface.co/google/cellgemma-e4b | **Apache-2.0** ([Gemma Apache 2.0](https://ai.google.dev/gemma/apache_2)) | `controls_sample.json` single-cell baseline expression profiles (`tahoe` solid carcinoma & `k562` hematologic malignancy), `kg_sentences.json` human functional gene-interaction triples, pretrained `ExpressionDecoder` global baselines (`tahoe`, `k562`, `rpe1`, `hepg2`, `parse`), and `_generated`-stamped *in silico* perturbation runs |
| 2 | **Open Targets Platform (v4 API)** | Open Targets (EMBL-EBI, Wellcome Sanger, Pharma Consortium) | https://platform.opentargets.org/ | **CC0-1.0** (Public Domain Dedication) | Target gene metadata, clinical/approved drug candidates, clinical phases, disease indications (`EFO`/`MONDO`), and FDA drug warning annotations |
| 3 | **Reactome Pathway Knowledgebase** | Reactome Consortium | https://reactome.org/license | **CC0-1.0** (Public Domain Dedication) | Human signaling, antigen-regulation, and resistance pathways (`PARTICIPATES_IN`) |
| 4 | **HGNC** | HUGO Gene Nomenclature Committee | https://www.genenames.org/about/license/ | **CC0-1.0 / Public Domain** | Canonical uppercase human protein-coding gene symbols (`Gene.symbol`) aligned 1-to-1 with `CellGemma`'s ~20K gene token vocabulary |
| 5 | **NCBI PubChem (PUG REST)** | US National Library of Medicine (NIH) | https://pubchem.ncbi.nlm.nih.gov/ | **US Public Domain** | Canonical / isomeric SMILES strings on `:Drug` nodes for `CellGemma` small-molecule perturbation conditioning |
| 6 | **NCI CTCAE v5.0** | US National Cancer Institute (NIH) | https://ctep.cancer.gov/protocoldevelopment/electronic_applications/ctc.htm | **US Public Domain** | Organ-system adverse-event taxonomy (`SOC -> AdverseEvent`, `SUBCLASS_OF`) used for `OEH` hierarchical safety roll-ups in place of proprietary MedDRA |
| 7 | **OBO Cell Ontology (`CL`)** | OBO Foundry / Cell Ontology Consortium | https://obophenotype.github.io/cell-ontology/ | **CC-BY-4.0** | Canonical cell-type lineage hierarchy (`CellType`, `IS_A`) linking malignant and healthy bystander `:CellState` nodes |
| 8 | **Gene Ontology (`GO`)** | Gene Ontology Consortium | https://geneontology.org/docs/go-citation-policy/ | **CC-BY-4.0** | Biological process, molecular function, and cellular component annotations (`ANNOTATED_WITH`) |

---

## Required Attributions (`CC-BY-4.0` & `Apache-2.0`)

- **CellGemma:** Google DeepMind (2026), *CellGemma (`google/cellgemma-e4b`)*, licensed under Apache License 2.0 (`https://huggingface.co/google/cellgemma-e4b`).
- **Cell Ontology (`CL`):** Diehl AD et al., *The Cell Ontology 2016: enhanced content, modularization, and ontology interoperability*, J Biomed Semantics (CC-BY-4.0).
- **Gene Ontology (`GO`):** The Gene Ontology Consortium, *The Gene Ontology knowledgebase in 2023*, Genetics (CC-BY-4.0).
- **Open Targets & Reactome:** Public Domain (`CC0-1.0`); attributed for scientific provenance.

---

## Multi-Layer Provenance Separation (`TRUST-05`)

`cell-kg` strictly separates experimental/clinical public records from model-predicted *in silico* perturbation edges:

1. **`cell-kg-base.sgsnap` (`provenance = "public-primary"`):** Contains **zero** model-generated predictions — only curated public pathways, drugs, ontologies, interactions, and measured single-cell control baselines.
2. **`cell-kg-perturbed.sgsnap` (`+ _generated = true`):** Adds `:PerturbationRun` nodes and `:UPREGULATES` / `:DOWNREGULATES` / `:DRIVES` / `:APPLIED_TO` edges produced by `google/cellgemma-e4b` + `ExpressionDecoder`. Every generated node and edge carries `_generated: true`, `generator_model: "google/cellgemma-e4b"`, and `provenance: "in-silico-cellgemma"`, so any caller can exclude *in silico* predictions with a single predicate: `WHERE r._generated IS NULL`.
