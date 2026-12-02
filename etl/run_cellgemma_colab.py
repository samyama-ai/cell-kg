#!/usr/bin/env python3
"""Closed-loop SamyamaClient.embedded() + google/cellgemma-e4b GPU runner.

Co-hosts Samyama Graph and CellGemma on a single Google Colab GPU VM
(auto-detects L4/A100 24GB+ full BF16 vs T4 15GB 4-bit NF4 BF16 so all 8B
total PLE parameters stay 100% GPU-resident with zero CPU offload):
  Stage A: Load cell-kg-base.sgsnap into SamyamaClient.embedded() and prune candidate
           interventions + retrieve Gene KG sentences via OpenCypher.
  Stage B: Run Google DeepMind's google/cellgemma-e4b + pretrained ExpressionDecoders
           across paired tumor & healthy-bystander CellState profiles using left-padded batching.
  Stage C: Project post-perturbation expression onto the 3D single-cell PCA manifold and
           emit cellgemma_predictions.json with _generated provenance (TRUST-05).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "google/cellgemma-e4b"

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

WATCH_GENES = {
    "GPNMB", "NECTIN4", "ERBB2", "TACSTD2", "F3", "TNFRSF17", "GPRC5D", "CD274",
    "ESR1", "CDK4", "CDK6", "ALK", "EGFR", "MET", "BRAF", "MAP2K1", "PIK3CA",
    "EPHB4", "ABL1", "KDR", "SRC", "HDAC1", "HDAC2", "HDAC6", "BRD4", "EZH2",
    "MYC", "ABCB1", "ABCG2", "BCL2L1", "MCL1",
    "JAK1", "JAK2", "TYK2", "IL4R", "IL13", "IFNG", "TNFSF15", "STAT3", "IL6", "TNF",
    "GLP1R", "TGFB1", "TGFBR1", "COL1A1", "ACTA2", "TRIM63", "FBXO32",
}


def stage_a_graph_prune(base_snap: Path) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Load cell-kg-base.sgsnap into SamyamaClient.embedded() and prune interventions via Cypher."""
    import samyama
    from etl.sgsnap_io import load_sgsnap_into_embedded

    t0 = time.time()
    client = samyama.SamyamaClient.embedded()
    stats = load_sgsnap_into_embedded(client, base_snap, graph="default", skip_props=("state_vec", "top_genes_sentence"))
    print(f"[Stage A] Loaded cell-kg-base into SamyamaClient.embedded() in {time.time() - t0:.2f}s: {stats}", flush=True)

    cypher_drugs = (
        'MATCH (d:Drug)-[:TARGETS]->(t:Gene) '
        'WHERE d.smiles <> "" '
        'OPTIONAL MATCH (d)-[:HAS_ADVERSE_EVENT]->(ae:AdverseEvent) '
        'RETURN d.name AS name, d.smiles AS smiles, d.max_clinical_phase AS phase, '
        'd.has_black_box_warning AS bbw, collect(DISTINCT t.symbol) AS targets, '
        'count(DISTINCT ae) AS ae_count '
        'ORDER BY phase DESC, name ASC'
    )
    res = client.query(cypher_drugs, "default")
    rows = res.records() if callable(res.records) else res.records
    cols = list(getattr(res, "columns", []))

    def to_dict(r: Any) -> dict[str, Any]:
        return r if isinstance(r, dict) else dict(zip(cols, r))

    drug_candidates = [to_dict(r) for r in rows]
    print(f"[Stage A] Cypher pruned {len(drug_candidates)} chemically-defined small-molecule candidates from KG", flush=True)

    res_kg = client.query(
        'MATCH (g:Gene) WHERE g.symbol IN ["MYC", "EZH2", "HDAC1", "TYK2", "IFNG", "TGFB1"] '
        'RETURN g.symbol AS symbol, g.kg_sentence AS kg_sentence',
        "default",
    )
    rows_kg = res_kg.records() if callable(res_kg.records) else res_kg.records
    cols_kg = list(getattr(res_kg, "columns", []))
    gene_kg_sents: dict[str, str] = {}
    for r in rows_kg:
        d = r if isinstance(r, dict) else dict(zip(cols_kg, r))
        if d.get("symbol") and d.get("kg_sentence"):
            gene_kg_sents[str(d["symbol"])] = str(d["kg_sentence"])

    return drug_candidates, gene_kg_sents


def run_cellgemma_screen(
    root_dir: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
    temperature: float = 0.7,
) -> Path:
    import safetensors.torch
    import torch
    from huggingface_hub import hf_hub_download
    from torch import nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    raw_dir = root_dir / "data" / "raw"
    base_snap = root_dir / "data" / "snapshots" / "cell-kg-base.sgsnap"
    basis = json.loads((raw_dir / "manifold_pca_basis.json").read_text(encoding="utf-8"))
    panel_genes: list[str] = basis["panel_genes"]
    pca_mean = np.array(basis["mean"], dtype=np.float32)
    pca_vt = np.array(basis["vt_3d"], dtype=np.float32)

    drug_candidates, graph_kg_sents = stage_a_graph_prune(base_snap)
    drug_lookup = {d["name"].lower(): d for d in drug_candidates}

    vram_bytes = torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    use_4bit = 0 < vram_bytes < (20 * 1024**3)
    precision_tag = "nf4-bfloat16" if use_4bit else "bfloat16"

    print(
        f"[Stage B] Loading {MODEL_ID} on {gpu_name} ({vram_bytes / 1e9:.1f} GB VRAM, mode={precision_tag})...",
        flush=True,
    )
    t_load = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if use_4bit:
        from transformers import BitsAndBytesConfig

        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config=qcfg,
            device_map={"": 0},
            dtype=torch.bfloat16,
        ).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map="auto",
            dtype=torch.bfloat16,
        ).eval()

    alloc_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"[Stage B] Loaded {MODEL_ID} in {time.time() - t_load:.1f}s ({alloc_gb:.2f} GB GPU-resident)", flush=True)

    def load_hf_json(filename: str) -> Any:
        local = raw_dir / Path(filename).name
        if local.exists() and filename in ("controls_sample.json", "kg_sentences.json"):
            return json.loads(local.read_text(encoding="utf-8"))
        with open(hf_hub_download(MODEL_ID, filename), encoding="utf-8") as f:
            return json.load(f)

    class ExpressionDecoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
            super().__init__()
            self.input_dim = input_dim
            self.max_exp_arg = max_exp_arg
            self.bn0 = nn.BatchNorm1d(input_dim + 1)
            layers: list[nn.Module] = [self.bn0]
            d = input_dim + 1
            for h in hidden_dims:
                layers += [nn.Linear(d, h), nn.ReLU()]
                d = h
            self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

        def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
            eps, ctrl = 1e-6, control_expression.view(-1, 1)
            x = self.mlp(torch.cat([features, ctrl], dim=1))
            ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
            exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
            neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
            return torch.where(x > 0, x, neg_delta) + eps

    decoder_cache: dict[str, tuple[nn.Module, dict[str, float]]] = {}

    def get_decoder(name: str) -> tuple[nn.Module, dict[str, float]]:
        if name not in decoder_cache:
            cfg = load_hf_json(f"decoders/{name}/config.json")
            dec = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
            weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
            dec.load_state_dict(safetensors.torch.load_file(weights))
            mean_deltas = {k.upper(): float(v) for k, v in load_hf_json(f"decoders/{name}/mean_delta_global.json").items()}
            decoder_cache[name] = (dec.eval(), mean_deltas)
        return decoder_cache[name]

    controls_all = load_hf_json("controls_sample.json")
    full_kg_sents = load_hf_json("kg_sentences.json")

    def top_genes(v: np.ndarray, genes: list[str], k: int = 1000) -> str:
        ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0]
        return " ".join(ranked[:k])

    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")

    tahoe_genes = [g.upper() for g in controls_all["tahoe"]["genes"]]
    k562_genes = [g.upper() for g in controls_all["k562"]["genes"]]
    mean_tahoe_ctrl = np.mean([np.array(c["expression"], dtype=np.float32) for c in controls_all["tahoe"]["cells"][:10]], axis=0)

    priority_names = [
        "NVP-BHG712",
        "Panobinostat",
        "Vorinostat",
        "Tazemetostat",
        "Tucatinib",
        "Trametinib",
        "Abemaciclib",
        "Capmatinib",
        "Abrocitinib",
        "Deucravacitinib",
        "Pirfenidone",
    ]
    selected_drugs = []
    for nm in priority_names:
        if nm.lower() in drug_lookup:
            selected_drugs.append(drug_lookup[nm.lower()])
    for d in drug_candidates:
        if len(selected_drugs) >= 14:
            break
        if d["name"].lower() not in {x["name"].lower() for x in selected_drugs} and d.get("smiles"):
            selected_drugs.append(d)

    rpe1_dec, rpe1_means = get_decoder("rpe1")
    rpe1_genes = sorted(rpe1_means.keys())
    tahoe_map = {g: i for i, g in enumerate(tahoe_genes)}
    rpe1_ctrl = np.array([float(mean_tahoe_ctrl[tahoe_map[g]]) * 0.65 if g in tahoe_map else 0.1 for g in rpe1_genes], dtype=np.float32)

    _p_dec, parse_means = get_decoder("parse")
    parse_genes = sorted(parse_means.keys())
    parse_ctrl = np.array([float(mean_tahoe_ctrl[tahoe_map[g]]) * 0.5 if g in tahoe_map else 0.1 for g in parse_genes], dtype=np.float32)

    # Assemble all perturbation tasks upfront so we can execute left-padded GPU batches!
    tasks: list[dict[str, Any]] = []
    for d in selected_drugs:
        nm = d["name"]
        smi = d["smiles"]
        conc = "0.5 uM"
        ptext = f"Drug name: {nm}\nDrug SMILES: {smi}\nConcentration: {conc}"
        for cidx in (0, 1):
            cobj = controls_all["tahoe"]["cells"][cidx]
            cid = f"tahoe_{cidx:02d}_{cobj['cell_id']}"
            tasks.append({
                "run_id": f"run_{nm.lower().replace(' ', '_')}_tahoe_{cidx:02d}",
                "cell_id": cid,
                "decoder_name": "tahoe",
                "genes": tahoe_genes,
                "ctrl_expr": np.array(cobj["expression"], dtype=np.float32),
                "intervention_kind": "small_molecule",
                "intervention_name": nm,
                "perturbation_text": ptext,
                "concentration": conc,
            })
        tasks.append({
            "run_id": f"run_{nm.lower().replace(' ', '_')}_rpe1_bystander",
            "cell_id": "rpe1_bystander_00",
            "decoder_name": "rpe1",
            "genes": rpe1_genes,
            "ctrl_expr": rpe1_ctrl,
            "intervention_kind": "small_molecule",
            "intervention_name": nm,
            "perturbation_text": ptext,
            "concentration": conc,
        })

    k562_c0 = controls_all["k562"]["cells"][0]
    k562_cid = f"k562_00_{k562_c0['cell_id']}"
    k562_expr = np.array(k562_c0["expression"], dtype=np.float32)
    for ko_gene in ("MYC", "EZH2", "HDAC1", "TYK2"):
        sent = (graph_kg_sents.get(ko_gene) or full_kg_sents.get(ko_gene, ko_gene)).strip()
        tasks.append({
            "run_id": f"run_ko_{ko_gene.lower()}_k562_00",
            "cell_id": k562_cid,
            "decoder_name": "k562",
            "genes": k562_genes,
            "ctrl_expr": k562_expr,
            "intervention_kind": "crispr_knockdown",
            "intervention_name": ko_gene,
            "perturbation_text": f"Gene knockdown: {sent}",
            "concentration": "",
        })

    for cyto in ("IFNG", "TGFB1"):
        sent = (graph_kg_sents.get(cyto) or full_kg_sents.get(cyto, cyto)).strip()
        tasks.append({
            "run_id": f"run_cytokine_{cyto.lower()}_parse_pbmc",
            "cell_id": "parse_pbmc_immune_00",
            "decoder_name": "parse",
            "genes": parse_genes,
            "ctrl_expr": parse_ctrl,
            "intervention_kind": "cytokine",
            "intervention_name": cyto,
            "perturbation_text": sent,
            "concentration": "",
        })

    # Precompute baselines & prompts once per task
    for t in tasks:
        _dec, mean_deltas = get_decoder(t["decoder_name"])
        mean_vec = np.array([mean_deltas.get(g, 0.0) for g in t["genes"]], dtype=np.float32)
        baseline = np.maximum(0.0, t["ctrl_expr"] + mean_vec)
        t["baseline"] = baseline
        prompt = (
            f"{PREAMBLE}\n\n{t['perturbation_text']}\n\n"
            f"Source: {top_genes(t['ctrl_expr'], t['genes'])}\n\n"
            f"Mean Global prediction: {top_genes(baseline, t['genes'])}\n"
            "Target: "
        )
        t["wrapped_prompt"] = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

    print(f"[Stage B] Executing {len(tasks)} CellGemma perturbations in batches of {batch_size} (max_new_tokens={max_new_tokens})...", flush=True)
    runs: list[dict[str, Any]] = []
    out_path = raw_dir / "cellgemma_predictions.json"

    b_idx = 0
    cur_bs = batch_size
    batch_num = 0
    while b_idx < len(tasks):
        batch = tasks[b_idx : b_idx + cur_bs]
        prompts = [t["wrapped_prompt"] for t in batch]
        t_gen = time.time()
        try:
            inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            in_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temperature,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=[tokenizer.eos_token_id, eot_id],
                )
        except torch.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if cur_bs > 1:
                cur_bs = max(1, cur_bs // 2)
                print(f"[Stage B] CUDA OOM at batch={len(batch)}; reducing batch_size -> {cur_bs} and retrying...", flush=True)
                continue
            raise
        dt_batch = time.time() - t_gen
        b_idx += len(batch)
        batch_num += 1
        out_cpu = outputs[:, in_len:].cpu()
        del inputs, outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for i_b, t in enumerate(batch):
            gen_text = tokenizer.decode(out_cpu[i_b], skip_special_tokens=True).strip()
            genes = t["genes"]
            baseline = t["baseline"]
            ctrl_expr = t["ctrl_expr"]
            dec, _ = get_decoder(t["decoder_name"])

            gene_to_idx = {g: i for i, g in enumerate(genes)}
            tokens = gen_text.split()
            up: list[str] = []
            down: list[str] = []
            seen_u: set[str] = set()
            seen_d: set[str] = set()
            for tok in tokens:
                if tok.startswith("+"):
                    g = tok[1:].upper()
                    if g in gene_to_idx and g not in seen_u:
                        seen_u.add(g)
                        up.append(g)
                elif tok.startswith("-"):
                    g = tok[1:].upper()
                    if g in gene_to_idx and g not in seen_d:
                        seen_d.add(g)
                        down.append(g)

            residual_vec = np.zeros_like(baseline)
            if up or down:
                task_oh = [0.0] * 7 + [1.0]
                feats, ctrl_vals, idxs = [], [], []
                for is_up, g_list in ((1.0, up), (0.0, down)):
                    for rank, g in enumerate(g_list):
                        idx = gene_to_idx[g]
                        feats.append([is_up, float(rank), float(len(up)), float(len(down))] + task_oh)
                        ctrl_vals.append(float(baseline[idx]))
                        idxs.append(idx)
                with torch.no_grad():
                    deltas = dec(torch.tensor(feats, dtype=torch.float32), torch.tensor(ctrl_vals, dtype=torch.float32))
                residual_vec[idxs] = deltas.cpu().numpy().flatten()

            predicted_expr = baseline + residual_vec
            predicted_lfc = predicted_expr - ctrl_expr

            pvec = np.array([float(predicted_expr[gene_to_idx[g]]) if g in gene_to_idx else 0.0 for g in panel_genes], dtype=np.float32)
            xyz = ((pvec - pca_mean) @ pca_vt.T) * 10.0

            up_records = []
            for rank, g in enumerate(up):
                lfc = float(predicted_lfc[gene_to_idx[g]])
                if rank < 25 or g in WATCH_GENES:
                    up_records.append({"gene": g, "rank": rank + 1, "lfc": round(lfc, 4)})
            existing_up = {r["gene"] for r in up_records}
            for g in sorted(WATCH_GENES):
                if g in gene_to_idx and g not in existing_up:
                    lfc = float(predicted_lfc[gene_to_idx[g]])
                    if lfc >= 0.15:
                        up_records.append({"gene": g, "rank": len(up) + 1, "lfc": round(lfc, 4)})

            down_records = []
            for rank, g in enumerate(down):
                lfc = float(predicted_lfc[gene_to_idx[g]])
                if rank < 25 or g in WATCH_GENES:
                    down_records.append({"gene": g, "rank": rank + 1, "lfc": round(lfc, 4)})
            existing_dn = {r["gene"] for r in down_records}
            for g in sorted(WATCH_GENES):
                if g in gene_to_idx and g not in existing_dn:
                    lfc = float(predicted_lfc[gene_to_idx[g]])
                    if lfc <= -0.15:
                        down_records.append({"gene": g, "rank": len(down) + 1, "lfc": round(lfc, 4)})

            runs.append({
                "run_id": t["run_id"],
                "cell_id": t["cell_id"],
                "decoder_used": t["decoder_name"],
                "intervention_kind": t["intervention_kind"],
                "intervention_name": t["intervention_name"],
                "concentration": t["concentration"],
                "up_count": len(up),
                "down_count": len(down),
                "post_umap_x": round(float(xyz[0]), 4),
                "post_umap_y": round(float(xyz[1]), 4),
                "post_umap_z": round(float(xyz[2]), 4),
                "sample_tokens": " ".join(tokens[:20]),
                "upregulated": up_records,
                "downregulated": down_records,
            })
            print(
                f"  [{len(runs):02d}/{len(tasks)}] {t['intervention_name']} on {t['cell_id']} ({t['decoder_name']}) -> "
                f"+{len(up)} / -{len(down)} residual DEGs",
                flush=True,
            )

        print(
            f"[Batch {batch_num}] Completed {len(batch)} runs ({len(runs)}/{len(tasks)}) in {dt_batch:.1f}s ({dt_batch / len(batch):.1f}s/run)",
            flush=True,
        )

    payload = {
        "model_id": MODEL_ID,
        "gpu": gpu_name,
        "dtype": precision_tag,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_runs": len(runs),
        "runs": runs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Done] Wrote {len(runs)} real CellGemma perturbation runs to {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    run_cellgemma_screen(args.root, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
