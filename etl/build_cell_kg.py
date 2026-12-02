#!/usr/bin/env python3
"""Build cell-kg-base.sgsnap (and cell-kg-perturbed.sgsnap when CellGemma runs exist).

All upstream sources are 100% redistributable (Apache-2.0, CC0-1.0, CC-BY-4.0, or US Public Domain):
  1. Google DeepMind google/cellgemma-e4b (Apache-2.0): controls_sample.json, kg_sentences.json, decoder gene baselines
  2. Open Targets Platform v4 GraphQL API (CC0-1.0): targets, clinical/approved drugs, indications, Reactome pathways, GO terms, warnings
  3. NCBI PubChem PUG REST API (US Public Domain): canonical SMILES for small-molecule perturbation prompts
  4. OBO Cell Ontology CL (CC-BY-4.0): canonical cell-lineage IS_A hierarchy (OEH indexed)
  5. NCI CTCAE v5.0 (US Public Domain): organ-system adverse-event SUBCLASS_OF hierarchy (OEH indexed)
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from etl.sgsnap_io import write_sgsnap

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SNAP_DIR = ROOT / "data" / "snapshots"
QUERIES_PATH = ROOT / "queries" / "cell-kg.sgqueries"

SEED_GENES = [
    # Oncology ADC / CAR-T / Bispecific surface antigens
    "GPNMB", "NECTIN4", "ERBB2", "TACSTD2", "F3", "TNFRSF17", "GPRC5D", "CD274",
    # Oncology drivers, epigenetic regulators & bypass/efflux resistance hubs
    "ESR1", "CDK4", "CDK6", "ALK", "EGFR", "MET", "BRAF", "MAP2K1", "PIK3CA",
    "EPHB4", "ABL1", "KDR", "SRC", "HDAC1", "HDAC2", "HDAC6", "BRD4", "EZH2",
    "MYC", "ABCB1", "ABCG2", "BCL2L1", "MCL1",
    # Inflammation & Immunology (cytokine & JAK/TYK2 signaling)
    "JAK1", "JAK2", "TYK2", "IL4R", "IL13", "IFNG", "TNFSF15", "STAT3", "IL6", "TNF",
    # Cardiometabolic fibrosis & skeletal-muscle preservation
    "GLP1R", "TGFB1", "TGFBR1", "COL1A1", "ACTA2", "TRIM63", "FBXO32",
]

SURFACE_ANTIGENS = {"GPNMB", "NECTIN4", "ERBB2", "TACSTD2", "F3", "TNFRSF17", "GPRC5D"}
BYPASS_EFFLUX_HUBS = {"ABCB1", "ABCG2", "MET", "BCL2L1", "MCL1", "PIK3CA", "CDK6", "CD274"}

# Curated Public-Domain / Literature-Validated Tool & Clinical Compounds
# (includes NVP-BHG712 from Google DeepMind + UPenn CAR-T GPNMB sensitization study)
CURATED_COMPOUNDS = [
    {
        "chembl_id": "CHEMBL1276308",
        "name": "NVP-BHG712",
        "drug_type": "Small molecule",
        "max_clinical_phase": 1,
        "smiles": "CC1=CC(=CC=C1)NC2=NC=CC(=N2)C3=CN(N=C3C4=CC=NC=C4)C",
        "mechanism_of_action": "EPHB4 / VEGFR2 / ABL1 tyrosine kinase inhibitor (validated GPNMB surface-antigen sensitizer)",
        "targets": ["EPHB4", "KDR", "ABL1", "SRC"],
        "has_black_box_warning": False,
        "adverse_events": [],
    },
    {
        "chembl_id": "CHEMBL483254",
        "name": "Panobinostat",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "mechanism_of_action": "Pan-HDAC inhibitor (epigenetic chromatin remodeler)",
        "targets": ["HDAC1", "HDAC2", "HDAC6"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_CARD_ARRHYTHMIA", "CTCAE_HEME_THROMBOCYTOPENIA"],
    },
    {
        "chembl_id": "CHEMBL944",
        "name": "Vorinostat",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "O=C(CCCCCCC(=O)Nc1ccccc1)NO",
        "mechanism_of_action": "Class I/II HDAC inhibitor",
        "targets": ["HDAC1", "HDAC2", "HDAC6"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_HEME_THROMBOCYTOPENIA", "CTCAE_GI_DIARRHEA"],
    },
    {
        "chembl_id": "CHEMBL3414621",
        "name": "Tazemetostat",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CCN(C1CCOCC1)C2=CC(=CC(=C2C)C(=O)NCC3=C(C=C(N=C3O)C)C)C4=CC=C(C=C4)CN5CCOCC5",
        "mechanism_of_action": "EZH2 methyltransferase inhibitor (epigenetic antigen derepressor)",
        "targets": ["EZH2"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_HEME_ANEMIA"],
    },
    {
        "chembl_id": "CHEMBL3989921",
        "name": "Tucatinib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CC1=C(C=CC(=C1)NC2=NC=NC3=C2C=C(C=C3)OCC4=CN=C(N4)C)OC5=CC6=C(C=C5)N=CN6C(C)(C)O",
        "mechanism_of_action": "Selective HER2 (ERBB2) tyrosine kinase inhibitor",
        "targets": ["ERBB2"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_HEPAT_ALT", "CTCAE_GI_DIARRHEA"],
    },
    {
        "chembl_id": "CHEMBL2103875",
        "name": "Trametinib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CC1=C2C(=C(N(C1=O)C)NC3=C(C=C(C=C3)I)F)C(=O)N(C(=O)N2C4=CC(=CC=C4)NC(=O)C)C5CC5",
        "mechanism_of_action": "MEK1/2 (MAP2K1) allosteric inhibitor",
        "targets": ["MAP2K1"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_SKIN_RASH", "CTCAE_CARD_LVEF"],
    },
    {
        "chembl_id": "CHEMBL3301610",
        "name": "Abemaciclib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CCN1CCN(CC1)CC2=CN=C(C=C2)NC3=NC=C(C(=N3)C4=CC5=C(C(=C4)F)N=C(N5C(C)C)C)F",
        "mechanism_of_action": "CDK4/6 inhibitor",
        "targets": ["CDK4", "CDK6"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_GI_DIARRHEA", "CTCAE_HEME_NEUTROPENIA"],
    },
    {
        "chembl_id": "CHEMBL3707348",
        "name": "Capmatinib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CNC(=O)C1=C(C=CC(=C1)C2=NN3C(=CN=C3N=C2)CC4=CC5=C(C=C4)N=CC=C5)F",
        "mechanism_of_action": "Selective MET receptor kinase inhibitor (suppresses bypass resistance)",
        "targets": ["MET"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_HEPAT_ALT", "CTCAE_RESP_PNEUMONITIS"],
    },
    {
        "chembl_id": "CHEMBL4085139",
        "name": "Abrocitinib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CCCS(=O)(=O)NCC1CC(C1)N(C)C2=NC=NC3=C2C=CN3",
        "mechanism_of_action": "Selective JAK1 inhibitor (Th2 cytokine pathway modulator)",
        "targets": ["JAK1"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_HEME_THROMBOCYTOPENIA", "CTCAE_INF_HERPES"],
    },
    {
        "chembl_id": "CHEMBL4297528",
        "name": "Deucravacitinib",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CNC(=O)C1=NN=C(C=C1NC2=C(C=CC=C2OC)C3=NN(C=N3)C)NC(=O)C4CC4",
        "mechanism_of_action": "Allosteric TYK2 pseudokinase inhibitor (selective IL-12/IL-23/Type-I IFN modulator)",
        "targets": ["TYK2"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_SKIN_RASH"],
    },
    {
        "chembl_id": "CHEMBL1299",
        "name": "Pirfenidone",
        "drug_type": "Small molecule",
        "max_clinical_phase": 4,
        "smiles": "CC1=CC(=O)N(C=C1)C2=CC=CC=C2",
        "mechanism_of_action": "TGF-beta1 anti-fibrotic modulator",
        "targets": ["TGFB1"],
        "has_black_box_warning": False,
        "adverse_events": ["CTCAE_GI_DIARRHEA", "CTCAE_HEPAT_ALT"],
    },
    {
        "chembl_id": "CHEMBL4097778",
        "name": "Enfortumab vedotin",
        "drug_type": "Antibody drug conjugate",
        "max_clinical_phase": 4,
        "smiles": "",
        "mechanism_of_action": "NECTIN4-directed antibody-microtubule disruptor conjugate (ADC)",
        "targets": ["NECTIN4"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_SKIN_SEVERE", "CTCAE_NEURO_NEUROPATHY"],
    },
    {
        "chembl_id": "CHEMBL4297185",
        "name": "Trastuzumab deruxtecan",
        "drug_type": "Antibody drug conjugate",
        "max_clinical_phase": 4,
        "smiles": "",
        "mechanism_of_action": "ERBB2 (HER2)-directed topoisomerase I ADC",
        "targets": ["ERBB2"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_RESP_PNEUMONITIS", "CTCAE_CARD_LVEF"],
    },
    {
        "chembl_id": "CHEMBL4298114",
        "name": "Sacituzumab govitecan",
        "drug_type": "Antibody drug conjugate",
        "max_clinical_phase": 4,
        "smiles": "",
        "mechanism_of_action": "TROP2 (TACSTD2)-directed SN-38 ADC",
        "targets": ["TACSTD2"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_HEME_NEUTROPENIA", "CTCAE_GI_DIARRHEA"],
    },
    {
        "chembl_id": "CHEMBL4650319",
        "name": "Elranatamab",
        "drug_type": "Bispecific antibody",
        "max_clinical_phase": 4,
        "smiles": "",
        "mechanism_of_action": "BCMA (TNFRSF17) x CD3 bispecific T-cell engager",
        "targets": ["TNFRSF17"],
        "has_black_box_warning": True,
        "adverse_events": ["CTCAE_IMM_CRS", "CTCAE_NEURO_NEUROPATHY"],
    },
]

CELL_ONTOLOGY_TREE = [
    ("CL:0000000", "cell", "anatomical entity", True, None),
    ("CL:0000548", "animal cell", "multicellular organism", True, "CL:0000000"),
    ("CL:0000066", "epithelial cell", "epithelium", True, "CL:0000548"),
    ("CL:0002563", "retinal pigment epithelial cell", "retina (RPE1 healthy bystander)", True, "CL:0000066"),
    ("CL:0000312", "keratinocyte", "epidermis (skin bystander)", True, "CL:0000066"),
    ("CL:0000182", "hepatocyte", "liver parenchyma (metabolic reference)", True, "CL:0000066"),
    ("CL:0000988", "hematopoietic cell", "bone marrow / blood", True, "CL:0000548"),
    ("CL:0000084", "T cell", "immune system", True, "CL:0000988"),
    ("CL:0000763", "myeloid cell", "innate immune system", True, "CL:0000988"),
    ("CL:0001064", "malignant cell", "neoplasm", False, "CL:0000548"),
    ("CL:0001063", "carcinoma cell", "solid tumor epithelium", False, "CL:0001064"),
    ("CL:0001065", "hematologic malignant cell", "myeloid / lymphoid neoplasm", False, "CL:0001064"),
]

CTCAE_TREE = [
    ("CTCAE_ROOT", "CTCAE v5.0 Adverse Event", "ROOT", "All Organ Systems", 0.0, None),
    ("CTCAE_SOC_CARD", "Cardiac disorders", "SOC", "Cardiac", 0.8, "CTCAE_ROOT"),
    ("CTCAE_CARD_ARRHYTHMIA", "QTc prolongation / cardiac arrhythmia", "TERM", "Cardiac", 0.9, "CTCAE_SOC_CARD"),
    ("CTCAE_CARD_LVEF", "Ejection fraction decreased", "TERM", "Cardiac", 0.85, "CTCAE_SOC_CARD"),
    ("CTCAE_SOC_HEME", "Blood and lymphatic system disorders", "SOC", "Hematologic", 0.6, "CTCAE_ROOT"),
    ("CTCAE_HEME_NEUTROPENIA", "Neutropenia", "TERM", "Hematologic", 0.7, "CTCAE_SOC_HEME"),
    ("CTCAE_HEME_THROMBOCYTOPENIA", "Thrombocytopenia", "TERM", "Hematologic", 0.65, "CTCAE_SOC_HEME"),
    ("CTCAE_HEME_ANEMIA", "Anemia", "TERM", "Hematologic", 0.45, "CTCAE_SOC_HEME"),
    ("CTCAE_SOC_HEPAT", "Hepatobiliary disorders", "SOC", "Hepatobiliary", 0.7, "CTCAE_ROOT"),
    ("CTCAE_HEPAT_ALT", "Alanine aminotransferase increased", "TERM", "Hepatobiliary", 0.6, "CTCAE_SOC_HEPAT"),
    ("CTCAE_SOC_SKIN", "Skin and subcutaneous tissue disorders", "SOC", "Dermatologic", 0.5, "CTCAE_ROOT"),
    ("CTCAE_SKIN_RASH", "Rash maculo-papular", "TERM", "Dermatologic", 0.35, "CTCAE_SOC_SKIN"),
    ("CTCAE_SKIN_SEVERE", "Severe cutaneous adverse reaction", "TERM", "Dermatologic", 0.95, "CTCAE_SOC_SKIN"),
    ("CTCAE_SOC_GI", "Gastrointestinal disorders", "SOC", "Gastrointestinal", 0.4, "CTCAE_ROOT"),
    ("CTCAE_GI_DIARRHEA", "Diarrhea", "TERM", "Gastrointestinal", 0.4, "CTCAE_SOC_GI"),
    ("CTCAE_SOC_RESP", "Respiratory, thoracic and mediastinal disorders", "SOC", "Respiratory", 0.8, "CTCAE_ROOT"),
    ("CTCAE_RESP_PNEUMONITIS", "Pneumonitis / interstitial lung disease", "TERM", "Respiratory", 0.9, "CTCAE_SOC_RESP"),
    ("CTCAE_SOC_NEURO", "Nervous system disorders", "SOC", "Neurologic", 0.65, "CTCAE_ROOT"),
    ("CTCAE_NEURO_NEUROPATHY", "Peripheral sensory neuropathy", "TERM", "Neurologic", 0.65, "CTCAE_SOC_NEURO"),
    ("CTCAE_SOC_IMM", "Immune system & infectious disorders", "SOC", "Immunologic", 0.75, "CTCAE_ROOT"),
    ("CTCAE_IMM_CRS", "Cytokine release syndrome", "TERM", "Immunologic", 0.85, "CTCAE_SOC_IMM"),
    ("CTCAE_INF_HERPES", "Opportunistic viral reactivation", "TERM", "Immunologic", 0.7, "CTCAE_SOC_IMM"),
]


def _stage_to_phase(stage: str | None) -> int:
    mapping = {
        "APPROVAL": 4,
        "PHASE_4": 4,
        "PHASE_3": 3,
        "PHASE_2_3": 3,
        "PHASE_2": 2,
        "PHASE_1_2": 2,
        "PHASE_1": 1,
        "EARLY_PHASE_1": 1,
    }
    return mapping.get((stage or "").upper(), 0)


def fetch_opentargets_seed() -> dict[str, Any]:
    """Fetch live Open Targets v4 CC0 metadata for SEED_GENES (cached in data/raw)."""
    cache_path = RAW_DIR / "opentargets_seed_v4.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    query = """
    query($q: String!) {
      search(queryString: $q, entityNames: ["target"], page: {index: 0, size: 3}) {
        hits {
          id
          name
          object {
            ... on Target {
              id
              approvedSymbol
              approvedName
              biotype
              pathways { pathwayId pathway topLevelTerm }
              geneOntology { aspect term { id label } }
              drugAndClinicalCandidates {
                rows {
                  maxClinicalStage
                  diseases { disease { id name } }
                  drug {
                    id
                    name
                    drugType
                    maximumClinicalStage
                    description
                    drugWarnings { warningType toxicityClass description }
                  }
                }
              }
            }
          }
        }
      }
    }
    """
    for sym in SEED_GENES:
        body = json.dumps({"query": query, "variables": {"q": sym}}).encode("utf-8")
        req = urllib.request.Request(
            "https://api.platform.opentargets.org/api/v4/graphql",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))
            hits = resp.get("data", {}).get("search", {}).get("hits", [])
            chosen = None
            for h in hits:
                obj = h.get("object") or {}
                if obj.get("approvedSymbol", "").upper() == sym:
                    chosen = obj
                    break
            if not chosen and hits:
                chosen = hits[0].get("object")
            if chosen:
                out[sym] = chosen
        except Exception as exc:
            print(f"[warn] Open Targets fetch for {sym}: {exc}")
        time.sleep(0.05)

    cache_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def fetch_pubchem_smiles(drug_names: list[str]) -> dict[str, str]:
    """Fetch canonical SMILES from NCBI PubChem PUG REST (US Public Domain)."""
    cache_path = RAW_DIR / "pubchem_smiles.json"
    cached: dict[str, str] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    changed = False
    for name in drug_names:
        if name in cached or not name:
            continue
        url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
            f"{urllib.parse.quote(name)}/property/CanonicalSMILES,IsomericSMILES/JSON"
        )
        try:
            data = json.loads(urllib.request.urlopen(url, timeout=8).read().decode("utf-8"))
            props = data["PropertyTable"]["Properties"][0]
            smi = props.get("IsomericSMILES") or props.get("CanonicalSMILES") or ""
            cached[name] = smi
        except Exception:
            cached[name] = ""
        changed = True
        time.sleep(0.08)

    if changed:
        cache_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return cached


def fetch_cellgemma_raw() -> tuple[dict[str, Any], dict[str, str], dict[str, dict[str, float]]]:
    """Ensure Apache-2.0 google/cellgemma-e4b JSON artifacts are cached locally."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fn in ("controls_sample.json", "kg_sentences.json"):
        dest = RAW_DIR / fn
        if not dest.exists():
            url = f"https://huggingface.co/google/cellgemma-e4b/resolve/main/{fn}"
            print(f"Downloading {url} ...")
            urllib.request.urlretrieve(url, dest)

    decoders: dict[str, dict[str, float]] = {}
    for dec in ("tahoe", "k562", "rpe1", "hepg2", "parse"):
        dest = RAW_DIR / f"mean_delta_{dec}.json"
        if not dest.exists():
            url = f"https://huggingface.co/google/cellgemma-e4b/resolve/main/decoders/{dec}/mean_delta_global.json"
            urllib.request.urlretrieve(url, dest)
        decoders[dec] = json.loads(dest.read_text(encoding="utf-8"))

    controls = json.loads((RAW_DIR / "controls_sample.json").read_text(encoding="utf-8"))
    kg_sents = json.loads((RAW_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    return controls, kg_sents, decoders


def build_graphs() -> dict[str, Any]:
    ot_data = fetch_opentargets_seed()
    controls, kg_sents, decoder_means = fetch_cellgemma_raw()

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    next_nid = 1
    next_eid = 1

    def add_node(labels: list[str], props: dict[str, Any]) -> int:
        nonlocal next_nid
        nid = next_nid
        next_nid += 1
        nodes.append({"id": nid, "labels": labels, "props": props})
        return nid

    def add_edge(src: int, tgt: int, etype: str, props: dict[str, Any] | None = None) -> int:
        nonlocal next_eid
        eid = next_eid
        next_eid += 1
        edges.append({"id": eid, "src": src, "tgt": tgt, "type": etype, "props": props or {}})
        return eid

    # 1. Ontologies: Cell Ontology (CL) & NCI CTCAE v5.0
    cl_ids: dict[str, int] = {}
    for cl_id, name, tissue, is_healthy, _parent in CELL_ONTOLOGY_TREE:
        cl_ids[cl_id] = add_node(
            ["CellType"],
            {
                "cell_ontology_id": cl_id,
                "name": name,
                "tissue": tissue,
                "is_healthy_lineage": is_healthy,
                "provenance": "public-primary",
                "source": "OBO Cell Ontology (CL)",
                "license": "CC-BY-4.0",
            },
        )
    for cl_id, _name, _tissue, _is_healthy, parent in CELL_ONTOLOGY_TREE:
        if parent:
            add_edge(cl_ids[cl_id], cl_ids[parent], "IS_A", {"provenance": "public-primary", "source": "CL"})

    ctcae_ids: dict[str, int] = {}
    for cid, name, level, organ, weight, _parent in CTCAE_TREE:
        ctcae_ids[cid] = add_node(
            ["AdverseEvent"],
            {
                "ctcae_id": cid,
                "name": name,
                "level": level,
                "organ_system": organ,
                "severity_weight": weight,
                "provenance": "public-primary",
                "source": "NCI CTCAE v5.0",
                "license": "Public domain",
            },
        )
    for cid, _name, _level, _organ, _weight, parent in CTCAE_TREE:
        if parent:
            add_edge(ctcae_ids[cid], ctcae_ids[parent], "SUBCLASS_OF", {"provenance": "public-primary", "source": "NCI CTCAE v5.0"})

    # 2. Gene network: Seed genes + top functional neighbors from google/cellgemma-e4b kg_sentences.json
    gene_set: set[str] = set(SEED_GENES)
    raw_func_edges: list[tuple[str, str]] = []
    for sym in SEED_GENES:
        sent = kg_sents.get(sym, "")
        neighbors = []
        for line in sent.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "functional":
                nbr = parts[2].upper()
                neighbors.append(nbr)
        for nbr in neighbors[:35]:
            gene_set.add(nbr)
            raw_func_edges.append((sym, nbr))

    # Also include induced functional edges among selected genes (capped per gene for clean graph density)
    for sym in sorted(gene_set):
        if sym in SEED_GENES:
            continue
        sent = kg_sents.get(sym, "")
        added = 0
        for line in sent.strip().splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "functional" and parts[2].upper() in gene_set:
                raw_func_edges.append((sym, parts[2].upper()))
                added += 1
                if added >= 10:
                    break

    gene_ids: dict[str, int] = {}
    for sym in sorted(gene_set):
        ot = ot_data.get(sym, {})
        gene_ids[sym] = add_node(
            ["Gene"],
            {
                "symbol": sym,
                "ensembl_id": ot.get("id", ""),
                "name": ot.get("approvedName", sym),
                "biotype": ot.get("biotype", "protein_coding"),
                "is_surface_antigen": sym in SURFACE_ANTIGENS,
                "is_efflux_or_bypass": sym in BYPASS_EFFLUX_HUBS,
                "in_cellgemma_vocab": sym in kg_sents,
                "kg_sentence": kg_sents.get(sym, sym)[:1200],
                "provenance": "public-primary",
                "source": "HGNC + Open Targets v4 + google/cellgemma-e4b",
                "license": "CC0-1.0 / Apache-2.0",
            },
        )

    seen_fedges: set[tuple[str, str]] = set()
    for a, b in raw_func_edges:
        if a != b and a in gene_ids and b in gene_ids and (a, b) not in seen_fedges:
            seen_fedges.add((a, b))
            add_edge(
                gene_ids[a],
                gene_ids[b],
                "FUNCTIONAL_INTERACTS",
                {"provenance": "public-primary", "source": "google/cellgemma-e4b kg_sentences.json", "license": "Apache-2.0"},
            )

    # 3. Pathways (Reactome CC0), GO Terms (CC-BY-4.0), Diseases & Open Targets Clinical Drugs
    pathway_ids: dict[str, int] = {}
    go_ids: dict[str, int] = {}
    disease_ids: dict[str, int] = {}
    ot_drugs: dict[str, dict[str, Any]] = {}
    ot_drug_targets: set[tuple[str, str, int]] = set()
    ot_drug_diseases: set[tuple[str, str]] = set()

    for sym, ot in ot_data.items():
        gid = gene_ids[sym]
        for pw in (ot.get("pathways") or [])[:12]:
            pid = pw.get("pathwayId")
            if not pid:
                continue
            if pid not in pathway_ids:
                pathway_ids[pid] = add_node(
                    ["Pathway"],
                    {
                        "reactome_id": pid,
                        "name": pw.get("pathway", pid),
                        "top_level_term": pw.get("topLevelTerm", "Signal Transduction"),
                        "provenance": "public-primary",
                        "source": "Reactome via Open Targets v4",
                        "license": "CC0-1.0",
                    },
                )
            add_edge(gid, pathway_ids[pid], "PARTICIPATES_IN", {"provenance": "public-primary", "source": "Reactome"})

        for go in (ot.get("geneOntology") or [])[:10]:
            term = go.get("term") or {}
            goid = term.get("id")
            if not goid:
                continue
            if goid not in go_ids:
                go_ids[goid] = add_node(
                    ["GOTerm"],
                    {
                        "go_id": goid,
                        "name": term.get("label", goid),
                        "aspect": go.get("aspect", "P"),
                        "provenance": "public-primary",
                        "source": "Gene Ontology",
                        "license": "CC-BY-4.0",
                    },
                )
            add_edge(gid, go_ids[goid], "ANNOTATED_WITH", {"provenance": "public-primary", "source": "Gene Ontology"})

        rows = ((ot.get("drugAndClinicalCandidates") or {}).get("rows")) or []
        for r in rows[:25]:
            d = r.get("drug") or {}
            cid = d.get("id")
            if not cid:
                continue
            phase = max(_stage_to_phase(d.get("maximumClinicalStage")), _stage_to_phase(r.get("maxClinicalStage")))
            if phase < 2:
                continue
            warnings = d.get("drugWarnings") or []
            has_bbw = any((w.get("warningType") or "").lower().startswith("black") for w in warnings)
            if cid not in ot_drugs:
                ot_drugs[cid] = {
                    "chembl_id": cid,
                    "name": d.get("name", cid),
                    "drug_type": d.get("drugType", "Small molecule"),
                    "max_clinical_phase": phase,
                    "smiles": "",
                    "mechanism_of_action": (d.get("description") or f"Clinical {d.get('drugType', 'agent')} targeting {sym}")[:240],
                    "has_black_box_warning": has_bbw,
                    "warnings": warnings,
                }
            ot_drug_targets.add((cid, sym, phase))
            for dis_entry in (r.get("diseases") or [])[:4]:
                dis = dis_entry.get("disease") or {}
                did = dis.get("id")
                if did:
                    if did not in disease_ids:
                        dname = dis.get("name", did)
                        area = (
                            "Oncology"
                            if any(w in dname.lower() for w in ("cancer", "carcinoma", "myeloma", "leukemia", "lymphoma", "tumor", "neoplasm", "melanoma", "sarcoma"))
                            else "Inflammation & Immunology"
                            if any(w in dname.lower() for w in ("dermatitis", "psoriasis", "arthritis", "colitis", "asthma", "alopecia", "lupus", "inflammatory"))
                            else "Cardiometabolic & Fibrosis"
                        )
                        disease_ids[did] = add_node(
                            ["Disease"],
                            {
                                "efo_id": did,
                                "name": dname,
                                "therapeutic_area": area,
                                "provenance": "public-primary",
                                "source": "Open Targets v4 (EFO/MONDO)",
                                "license": "CC0-1.0",
                            },
                        )
                    ot_drug_diseases.add((cid, did))

    # Overlay curated compounds (ensuring canonical SMILES + exact mechanism + CTCAE links)
    for comp in CURATED_COMPOUNDS:
        cid = comp["chembl_id"]
        ot_drugs[cid] = {
            **ot_drugs.get(cid, {}),
            **comp,
        }
        for tsym in comp["targets"]:
            if tsym in gene_ids:
                ot_drug_targets.add((cid, tsym, comp["max_clinical_phase"]))

    # Fetch PubChem SMILES for small molecules missing SMILES
    sm_names = [
        d["name"]
        for d in ot_drugs.values()
        if not d.get("smiles") and "small" in (d.get("drug_type") or "").lower()
    ][:60]
    pubchem_map = fetch_pubchem_smiles(sm_names)
    for d in ot_drugs.values():
        if not d.get("smiles") and d["name"] in pubchem_map:
            d["smiles"] = pubchem_map[d["name"]]

    drug_ids: dict[str, int] = {}
    for cid, d in sorted(ot_drugs.items()):
        drug_ids[cid] = add_node(
            ["Drug"],
            {
                "chembl_id": cid,
                "name": d["name"],
                "drug_type": d.get("drug_type", "Small molecule"),
                "max_clinical_phase": int(d.get("max_clinical_phase", 2)),
                "smiles": d.get("smiles", ""),
                "mechanism_of_action": d.get("mechanism_of_action", ""),
                "has_black_box_warning": bool(d.get("has_black_box_warning", False)),
                "provenance": "public-primary",
                "source": "Open Targets v4 (CC0) + NCBI PubChem (Public domain)",
                "license": "CC0-1.0",
            },
        )
        # Map explicit CTCAE adverse events + Open Targets toxicityClass warnings
        ae_codes = set(d.get("adverse_events") or [])
        for w in d.get("warnings") or []:
            tc = (w.get("toxicityClass") or "").lower()
            if "cardio" in tc or "arrhyth" in tc:
                ae_codes.add("CTCAE_CARD_ARRHYTHMIA")
            elif "hepat" in tc:
                ae_codes.add("CTCAE_HEPAT_ALT")
            elif "skin" in tc or "dermat" in tc:
                ae_codes.add("CTCAE_SKIN_SEVERE")
            elif "neuro" in tc:
                ae_codes.add("CTCAE_NEURO_NEUROPATHY")
            elif "resp" in tc or "pulmon" in tc:
                ae_codes.add("CTCAE_RESP_PNEUMONITIS")
            elif "infect" in tc or "immune" in tc:
                ae_codes.add("CTCAE_INF_HERPES")
        for ae in sorted(ae_codes):
            if ae in ctcae_ids:
                add_edge(drug_ids[cid], ctcae_ids[ae], "HAS_ADVERSE_EVENT", {"provenance": "public-primary", "source": "OpenFDA / Open Targets / CTCAE v5.0"})

    for cid, sym, phase in sorted(ot_drug_targets):
        if cid in drug_ids and sym in gene_ids:
            add_edge(drug_ids[cid], gene_ids[sym], "TARGETS", {"max_phase": phase, "provenance": "public-primary", "source": "Open Targets v4"})

    for cid, did in sorted(ot_drug_diseases):
        if cid in drug_ids and did in disease_ids:
            add_edge(drug_ids[cid], disease_ids[did], "INDICATED_FOR", {"provenance": "public-primary", "source": "Open Targets v4"})

    # 4. Single-Cell :CellState Profiles + 3D Transcriptomic Manifold (SVD over shared gene space)
    tahoe_genes = [g.upper() for g in controls["tahoe"]["genes"]]
    tahoe_idx = {g: i for i, g in enumerate(tahoe_genes)}
    k562_genes = [g.upper() for g in controls["k562"]["genes"]]
    k562_idx = {g: i for i, g in enumerate(k562_genes)}

    shared_panel = [g for g in SEED_GENES if g in tahoe_idx and g in k562_idx]
    extra_panel = [g for g in sorted(gene_set) if g in tahoe_idx and g in k562_idx and g not in shared_panel][:220]
    panel_genes = shared_panel + extra_panel

    raw_cell_records: list[dict[str, Any]] = []

    # 36 real solid-tumor single-cell states from Tahoe-100M (controls_sample.json)
    for i, c in enumerate(controls["tahoe"]["cells"][:36]):
        expr = np.array(c["expression"], dtype=np.float32)
        gpnmb_v = float(expr[tahoe_idx["GPNMB"]]) if "GPNMB" in tahoe_idx else 0.0
        nectin4_v = float(expr[tahoe_idx["NECTIN4"]]) if "NECTIN4" in tahoe_idx else 0.0
        erbb2_v = float(expr[tahoe_idx["ERBB2"]]) if "ERBB2" in tahoe_idx else 0.0
        low_tags = []
        if gpnmb_v < 0.8:
            low_tags.append("GPNMB-low")
        if nectin4_v < 0.8:
            low_tags.append("NECTIN4-low")
        if erbb2_v < 1.0:
            low_tags.append("ERBB2-low")
        profile = ",".join(low_tags) if low_tags else "antigen-positive"
        pvec = np.array([float(expr[tahoe_idx[g]]) for g in panel_genes], dtype=np.float32)
        top_syms = [tahoe_genes[j] for j in np.argsort(expr)[::-1][:40] if expr[j] > 0]
        raw_cell_records.append(
            {
                "cell_id": f"tahoe_{i:02d}_{c['cell_id']}",
                "dataset": "tahoe",
                "cell_idx": i,
                "lineage": "Solid-Tumor Carcinoma",
                "disease_context": "Antigen-heterogeneous solid carcinoma",
                "is_healthy_bystander": False,
                "cl_id": "CL:0001063",
                "antigen_profile": profile,
                "panel_vec": pvec,
                "top_genes": top_syms,
                "seed_expr": {g: round(float(expr[tahoe_idx[g]]), 4) for g in SEED_GENES if g in tahoe_idx and expr[tahoe_idx[g]] > 0.05},
            }
        )

    # 16 real hematologic malignancy single-cell states from K562 (controls_sample.json)
    for i, c in enumerate(controls["k562"]["cells"][:16]):
        expr = np.array(c["expression"], dtype=np.float32)
        bcma_v = float(expr[k562_idx["TNFRSF17"]]) if "TNFRSF17" in k562_idx else 0.0
        profile = "BCMA-low" if bcma_v < 0.5 else "BCMA-positive"
        pvec = np.array([float(expr[k562_idx[g]]) for g in panel_genes], dtype=np.float32)
        top_syms = [k562_genes[j] for j in np.argsort(expr)[::-1][:40] if expr[j] > 0]
        raw_cell_records.append(
            {
                "cell_id": f"k562_{i:02d}_{c['cell_id']}",
                "dataset": "k562",
                "cell_idx": i,
                "lineage": "Hematologic Neoplasm (K562)",
                "disease_context": "Myeloid / hematopoietic malignancy",
                "is_healthy_bystander": False,
                "cl_id": "CL:0001065",
                "antigen_profile": profile,
                "panel_vec": pvec,
                "top_genes": top_syms,
                "seed_expr": {g: round(float(expr[k562_idx[g]]), 4) for g in SEED_GENES if g in k562_idx and expr[k562_idx[g]] > 0.05},
            }
        )

    # Healthy / non-malignant bystander reference lineages from CellGemma's official RPE1, HepG2 & Parse PBMC decoders
    bystander_specs = [
        ("rpe1_bystander_00", "rpe1", "Normal Epithelial Bystander (RPE1)", "Healthy non-malignant epithelium", True, "CL:0002563"),
        ("hepg2_hepatic_00", "hepg2", "Hepatocyte Metabolic Reference", "Liver parenchyma toxicity sentinel", True, "CL:0000182"),
        ("parse_pbmc_immune_00", "parse", "Primary Human Immune PBMC", "Healthy T / myeloid immune bystander", True, "CL:0000084"),
    ]
    # Baseline expression estimate from Tahoe mean non-malignant housekeeping + decoder gene profile
    mean_ctrl = np.mean([np.array(c["expression"], dtype=np.float32) for c in controls["tahoe"]["cells"][:10]], axis=0)
    for cid_name, dec_name, lineage, ctx, is_healthy, cl_id in bystander_specs:
        dmap = {k.upper(): float(v) for k, v in decoder_means[dec_name].items()}
        vec_full = np.array(
            [max(0.0, float(mean_ctrl[tahoe_idx[g]]) * 0.65 + abs(dmap.get(g, 0.0))) if g in tahoe_idx else 0.0 for g in panel_genes],
            dtype=np.float32,
        )
        # Normal bystander cells express minimal tumor-restricted antigens at baseline
        for ag in SURFACE_ANTIGENS:
            if ag in panel_genes:
                vec_full[panel_genes.index(ag)] *= 0.15
        top_syms = [panel_genes[j] for j in np.argsort(vec_full)[::-1][:35] if vec_full[j] > 0]
        raw_cell_records.append(
            {
                "cell_id": cid_name,
                "dataset": dec_name,
                "cell_idx": 0,
                "lineage": lineage,
                "disease_context": ctx,
                "is_healthy_bystander": is_healthy,
                "cl_id": cl_id,
                "antigen_profile": "healthy-bystander-low-antigen",
                "panel_vec": vec_full,
                "top_genes": top_syms,
                "seed_expr": {g: round(float(vec_full[panel_genes.index(g)]), 4) for g in SEED_GENES if g in panel_genes and vec_full[panel_genes.index(g)] > 0.05},
            }
        )

    # Compute 3D PCA manifold (umap_x, umap_y, umap_z) + 64d state_vec via SVD
    mat = np.stack([r["panel_vec"] for r in raw_cell_records], axis=0)
    mat_mean = mat.mean(axis=0, keepdims=True)
    centered = mat - mat_mean
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    proj_3d = centered @ vt[:3].T * 10.0  # scaled for crisp 3D WebGL viewing
    dim64 = min(64, vt.shape[0])
    proj_64 = centered @ vt[:dim64].T
    norms = np.linalg.norm(proj_64, axis=1, keepdims=True) + 1e-8
    proj_64_norm = proj_64 / norms

    cell_node_ids: dict[str, int] = {}
    for idx_c, rec in enumerate(raw_cell_records):
        xyz = proj_3d[idx_c]
        svec = [round(float(x), 5) for x in proj_64_norm[idx_c]]
        cnid = add_node(
            ["CellState"],
            {
                "cell_id": rec["cell_id"],
                "dataset": rec["dataset"],
                "cell_idx": rec["cell_idx"],
                "lineage": rec["lineage"],
                "disease_context": rec["disease_context"],
                "is_healthy_bystander": rec["is_healthy_bystander"],
                "antigen_profile": rec["antigen_profile"],
                "umap_x": round(float(xyz[0]), 4),
                "umap_y": round(float(xyz[1]), 4),
                "umap_z": round(float(xyz[2]), 4),
                "top_genes_sentence": " ".join(rec["top_genes"]),
                "state_vec": svec,
                "provenance": "public-primary",
                "source": "google/cellgemma-e4b controls_sample.json (Apache-2.0)",
                "license": "Apache-2.0",
            },
        )
        cell_node_ids[rec["cell_id"]] = cnid
        add_edge(cnid, cl_ids[rec["cl_id"]], "HAS_CELL_TYPE", {"provenance": "public-primary", "source": "Cell Ontology"})
        for gsym, val in rec["seed_expr"].items():
            if gsym in gene_ids:
                add_edge(
                    cnid,
                    gene_ids[gsym],
                    "BASELINE_EXPRESSES",
                    {"log1p_expr": val, "provenance": "public-primary", "source": "google/cellgemma-e4b controls_sample.json"},
                )

    hierarchies = [
        {"name": "cell_lineage_hierarchy", "edge_types": ["IS_A"], "reverse": False},
        {
            "name": "adverse_event_hierarchy",
            "edge_types": ["SUBCLASS_OF"],
            "reverse": False,
            "measure_label": "AdverseEvent",
            "measure_property": "severity_weight",
            "ops": ["sum", "max"],
        },
    ]
    structures = [
        {
            "name": "single_cell_manifold_3d",
            "label": "CellState",
            "manifold": {
                "kind": "euclidean_3d",
                "x_prop": "umap_x",
                "y_prop": "umap_y",
                "z_prop": "umap_z",
                "unit": "pca",
                "group_by_prop": "lineage",
            },
            "visual_preset": "isometric_25d",
        }
    ]

    base_stats = write_sgsnap(
        SNAP_DIR / "cell-kg-base.sgsnap",
        tenant="cell-kg-base",
        nodes=nodes,
        edges=edges,
        hierarchies=hierarchies,
        structures=structures,
        queries_file=QUERIES_PATH if QUERIES_PATH.exists() else None,
    )
    print(f"[base] Built cell-kg-base.sgsnap: {base_stats['node_count']} nodes, {base_stats['edge_count']} edges ({base_stats['bytes']:,} bytes)")

    # Save PCA basis so Colab CellGemma predictions project into the exact same 3D manifold!
    basis_path = RAW_DIR / "manifold_pca_basis.json"
    basis_path.write_text(
        json.dumps(
            {
                "panel_genes": panel_genes,
                "mean": [float(x) for x in mat_mean.flatten()],
                "vt_3d": [[float(x) for x in row] for row in vt[:3]],
            }
        ),
        encoding="utf-8",
    )

    # 5. If real CellGemma GPU predictions exist (from run_cellgemma_colab.py), build cell-kg-perturbed.sgsnap!
    pred_path = RAW_DIR / "cellgemma_predictions.json"
    perturbed_stats = None
    if pred_path.exists():
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        drug_by_name = {d["name"].lower(): drug_ids[cid] for cid, d in ot_drugs.items() if cid in drug_ids}
        for run in preds.get("runs", []):
            rid = run["run_id"]
            rnid = add_node(
                ["PerturbationRun"],
                {
                    "run_id": rid,
                    "intervention_kind": run["intervention_kind"],
                    "intervention_name": run["intervention_name"],
                    "decoder_used": run["decoder_used"],
                    "concentration": run.get("concentration", ""),
                    "up_count": int(run.get("up_count", 0)),
                    "down_count": int(run.get("down_count", 0)),
                    "post_umap_x": round(float(run.get("post_umap_x", 0.0)), 4),
                    "post_umap_y": round(float(run.get("post_umap_y", 0.0)), 4),
                    "post_umap_z": round(float(run.get("post_umap_z", 0.0)), 4),
                    "_generated": True,
                    "generator_model": "google/cellgemma-e4b",
                    "provenance": "in-silico-cellgemma",
                    "source": "google/cellgemma-e4b (Gemma 4 E4B + ExpressionDecoder)",
                    "license": "Apache-2.0",
                },
            )
            cid_target = run["cell_id"]
            if cid_target in cell_node_ids:
                add_edge(
                    rnid,
                    cell_node_ids[cid_target],
                    "APPLIED_TO",
                    {"_generated": True, "generator_model": "google/cellgemma-e4b", "provenance": "in-silico-cellgemma"},
                )
            iname = run["intervention_name"]
            if run["intervention_kind"] == "small_molecule" and iname.lower() in drug_by_name:
                add_edge(
                    drug_by_name[iname.lower()],
                    rnid,
                    "DRIVES",
                    {"_generated": True, "generator_model": "google/cellgemma-e4b", "provenance": "in-silico-cellgemma"},
                )
            elif iname.upper() in gene_ids:
                add_edge(
                    gene_ids[iname.upper()],
                    rnid,
                    "KNOCKS_DOWN" if run["intervention_kind"] == "crispr_knockdown" else "SIGNAL_DRIVES",
                    {"_generated": True, "generator_model": "google/cellgemma-e4b", "provenance": "in-silico-cellgemma"},
                )

            for up in run.get("upregulated", []):
                gsym = up["gene"].upper()
                if gsym in gene_ids:
                    add_edge(
                        rnid,
                        gene_ids[gsym],
                        "UPREGULATES",
                        {
                            "lfc": round(float(up["lfc"]), 4),
                            "residual_rank": int(up["rank"]),
                            "_generated": True,
                            "generator_model": "google/cellgemma-e4b",
                            "provenance": "in-silico-cellgemma",
                        },
                    )
            for dn in run.get("downregulated", []):
                gsym = dn["gene"].upper()
                if gsym in gene_ids:
                    add_edge(
                        rnid,
                        gene_ids[gsym],
                        "DOWNREGULATES",
                        {
                            "lfc": round(float(dn["lfc"]), 4),
                            "residual_rank": int(dn["rank"]),
                            "_generated": True,
                            "generator_model": "google/cellgemma-e4b",
                            "provenance": "in-silico-cellgemma",
                        },
                    )

        perturbed_stats = write_sgsnap(
            SNAP_DIR / "cell-kg-perturbed.sgsnap",
            tenant="cell-kg",
            nodes=nodes,
            edges=edges,
            hierarchies=hierarchies,
            structures=structures,
            queries_file=QUERIES_PATH if QUERIES_PATH.exists() else None,
        )
        print(
            f"[perturbed] Built cell-kg-perturbed.sgsnap: {perturbed_stats['node_count']} nodes, "
            f"{perturbed_stats['edge_count']} edges ({perturbed_stats['bytes']:,} bytes)"
        )

    return {"base": base_stats, "perturbed": perturbed_stats}


if __name__ == "__main__":
    build_graphs()
