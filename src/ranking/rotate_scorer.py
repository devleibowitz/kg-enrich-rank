"""RotatE embedding scorer for out-of-KG indication ranking."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from pykeen.models import RotatE
from pykeen.nn.modules import RotatEInteraction
from pykeen.training import SLCWATrainingLoop
from pykeen.triples import TriplesFactory
from torch.optim import Adam

from src.kg.schema import PROJECT_ROOT

RANKING_DIR = Path(__file__).resolve().parent
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "embeddings"


def load_ranking_config(config_path: Path | None = None) -> dict:
    config_file = config_path or (RANKING_DIR / "config.yaml")
    with open(config_file, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_amnesia_split(
    df,
    num_drugs_to_hold_out=5,
    min_mechanisms=10,
    random_state=42,
    mode="validation",
):
    compound_edges = df[df["source_type"] == "Compound"]
    treat_counts = compound_edges[compound_edges["relation"] == "treat"].groupby("source_id").size()
    mech_counts = compound_edges[compound_edges["relation"] != "treat"].groupby("source_id").size()

    valid_candidates = treat_counts[treat_counts >= 1].index.intersection(
        mech_counts[mech_counts >= min_mechanisms].index
    )
    if len(valid_candidates) < num_drugs_to_hold_out:
        raise ValueError(f"Only {len(valid_candidates)} drugs meet the minimum edge criteria.")

    np.random.seed(random_state)
    amnesia_drugs = np.random.choice(valid_candidates, size=num_drugs_to_hold_out, replace=False)

    amnesia_mask = df["source_id"].isin(amnesia_drugs) | df["target_id"].isin(amnesia_drugs)
    amnesia_df = df[amnesia_mask].copy()
    train_df = df[~amnesia_mask].copy()
    mechanisms_df = amnesia_df[amnesia_df["relation"] != "treat"].copy()
    true_indications_df = amnesia_df[amnesia_df["relation"] == "treat"].copy()

    print(f"  {len(amnesia_drugs)} drugs held out | {len(train_df):,} training edges")

    save_dir = EMBEDDINGS_DIR / mode
    save_dir.mkdir(parents=True, exist_ok=True)
    mechanisms_df.to_csv(save_dir / "amnesia_mechanisms.csv", index=False)
    true_indications_df.to_csv(save_dir / "amnesia_true_indications.csv", index=False)
    train_df.to_parquet(save_dir / "amnesia_train_graph.parquet", index=False)
    return train_df, mechanisms_df, true_indications_df


def run_RotatE_training(train_df, mode="validation", training_cfg=None):
    training_cfg = training_cfg or {}
    embedding_dim = training_cfg.get("embedding_dim", 128)
    num_epochs = training_cfg.get("num_epochs", 100)
    batch_size = training_cfg.get("batch_size", 16384)
    device = training_cfg.get("device", "cpu")

    train_triples = train_df[["source_id", "relation", "target_id"]].values
    tf_production = TriplesFactory.from_labeled_triples(triples=train_triples)
    print(f"  {tf_production.num_entities:,} entities | {tf_production.num_triples:,} triples")

    model = RotatE(triples_factory=tf_production, embedding_dim=embedding_dim)
    training_loop = SLCWATrainingLoop(
        model=model,
        triples_factory=tf_production,
        optimizer=Adam(params=model.get_grad_params()),
    )
    training_loop.train(
        triples_factory=tf_production,
        num_epochs=num_epochs,
        batch_size=batch_size,
        use_tqdm=training_cfg.get("use_tqdm", True),
        clear_optimizer=True,
    )

    save_dir = EMBEDDINGS_DIR / mode
    save_dir.mkdir(parents=True, exist_ok=True)

    entity_tensor = model.entity_representations[0](indices=None).detach().cpu()
    relation_tensor = model.relation_representations[0](indices=None).detach().cpu()
    torch.save(entity_tensor, save_dir / f"RotatE_entities_{mode}.pt")
    torch.save(relation_tensor, save_dir / f"RotatE_relations_{mode}.pt")
    with open(save_dir / f"entity_mapping_{mode}.json", "w") as f:
        json.dump(tf_production.entity_to_id, f)
    with open(save_dir / f"relation_mapping_{mode}.json", "w") as f:
        json.dump(tf_production.relation_to_id, f)

    return training_loop, tf_production, device


def run_ookg_inference(
    training_loop,
    tf_production,
    train_df,
    mechanisms_df,
    true_indications_df,
    device,
    mode="validation",
    inference_cfg=None,
    results_dir=None,
    drkg_df=None,
):
    inference_cfg = inference_cfg or {}
    projection_epochs = inference_cfg.get("projection_epochs", 200)
    learning_rate = inference_cfg.get("learning_rate", 0.05)

    drug_name_map = drkg_df.groupby("source_id")["source_name"].first()
    disease_name_map = drkg_df.groupby("target_id")["target_name"].first()

    if training_loop is None:
        ent_to_id, rel_to_id, ent_tensor, rel_tensor, _ = load_artifacts(mode=mode)
        interaction = RotatEInteraction()
    else:
        model = training_loop.model
        device = model.device
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        ent_to_id = tf_production.entity_to_id
        rel_to_id = tf_production.relation_to_id
        ent_tensor = model.entity_representations[0](indices=None).detach()
        rel_tensor = model.relation_representations[0](indices=None).detach()
        interaction = model.interaction

    ent_tensor = ent_tensor.to(device)
    rel_tensor = rel_tensor.to(device)
    treat_repr = rel_tensor[rel_to_id["treat"]].unsqueeze(0)

    disease_names = [
        d for d in train_df[train_df["relation"] == "treat"]["target_id"].unique()
        if d in ent_to_id
    ]
    all_disease_repr = ent_tensor[torch.tensor([ent_to_id[d] for d in disease_names], device=device)]

    all_results = []
    for drug in mechanisms_df["source_id"].unique():
        drug_mechs = mechanisms_df[mechanisms_df["source_id"] == drug]
        r_repr = rel_tensor[[rel_to_id[r] for r in drug_mechs["relation"]]]
        t_repr = ent_tensor[[ent_to_id[t] for t in drug_mechs["target_id"]]]

        dummy = ent_tensor[0]
        if dummy.is_complex():
            vec = torch.nn.Parameter(torch.complex(torch.randn_like(dummy.real), torch.randn_like(dummy.imag)))
        else:
            vec = torch.nn.Parameter(torch.randn_like(dummy))
        opt = torch.optim.Adam([vec], lr=learning_rate)
        for epoch in range(projection_epochs):
            opt.zero_grad()
            loss = -interaction(h=vec.unsqueeze(0), r=r_repr.unsqueeze(1), t=t_repr.unsqueeze(1)).mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            scores = interaction(
                h=vec.unsqueeze(0), r=treat_repr.unsqueeze(1), t=all_disease_repr.unsqueeze(0)
            ).squeeze()
        pred_df = pd.DataFrame({"Disease": disease_names, "Score": scores.cpu().numpy()})
        pred_df = pred_df.sort_values("Score", ascending=False).reset_index(drop=True)
        pred_df["Rank"] = pred_df.index + 1
        pred_df["Disease Name"] = pred_df["Disease"].map(disease_name_map)

        for true_disease in true_indications_df[true_indications_df["source_id"] == drug]["target_id"]:
            if true_disease in pred_df["Disease"].values:
                rank = pred_df.loc[pred_df["Disease"] == true_disease, "Rank"].values[0]
                all_results.append({
                    "Drug": drug,
                    "Drug Name": drug_name_map.get(drug, drug),
                    "True_Indication": true_disease,
                    "Disease Name": disease_name_map.get(true_disease, true_disease),
                    "Predicted_Rank": rank,
                })

    results_df = pd.DataFrame(all_results)
    out_path = (results_dir or EMBEDDINGS_DIR / mode) / f"inference_results_{mode}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_path, index=False)
    print(f"  Saved {out_path}")
    return results_df


def load_artifacts(mode="validation", reference_graph_path=None):
    save_dir = EMBEDDINGS_DIR / mode
    with open(save_dir / f"entity_mapping_{mode}.json") as f:
        ent_to_id = json.load(f)
    with open(save_dir / f"relation_mapping_{mode}.json") as f:
        rel_to_id = json.load(f)
    ent_tensor = torch.load(save_dir / f"RotatE_entities_{mode}.pt", weights_only=True)
    rel_tensor = torch.load(save_dir / f"RotatE_relations_{mode}.pt", weights_only=True)

    if mode == "validation":
        graph_path = save_dir / "amnesia_train_graph.parquet"
    else:
        graph_path = PROJECT_ROOT / reference_graph_path
    return ent_to_id, rel_to_id, ent_tensor, rel_tensor, pd.read_parquet(graph_path)


def predict_novel_drug(
    xxx_000_df,
    drkg_df,
    mode="production",
    device="cpu",
    reference_graph_path=None,
    inference_cfg=None,
) -> pd.DataFrame:
    inference_cfg = inference_cfg or {}
    ent_to_id, rel_to_id, ent_tensor, rel_tensor, full_df = load_artifacts(mode, reference_graph_path)
    ent_tensor, rel_tensor = ent_tensor.to(device), rel_tensor.to(device)

    drug = xxx_000_df["source_id"].iloc[0]
    mechs = xxx_000_df[
        xxx_000_df["relation"].isin(rel_to_id)
        & xxx_000_df["target_id"].isin(ent_to_id)
        & (xxx_000_df["relation"] != "treat")
    ]
    if mechs.empty:
        print(f"  No valid anchors for {drug}")
        return pd.DataFrame()

    r_repr = rel_tensor[[rel_to_id[r] for r in mechs["relation"]]]
    t_repr = ent_tensor[[ent_to_id[t] for t in mechs["target_id"]]]
    dummy = ent_tensor[0]
    vec = torch.nn.Parameter(
        torch.complex(torch.randn_like(dummy.real), torch.randn_like(dummy.imag))
        if dummy.is_complex()
        else torch.randn_like(dummy)
    )
    interaction = RotatEInteraction()
    opt = torch.optim.Adam([vec], lr=inference_cfg.get("learning_rate", 0.05))
    for _ in range(inference_cfg.get("projection_epochs", 200)):
        opt.zero_grad()
        (-interaction(h=vec.unsqueeze(0), r=r_repr.unsqueeze(1), t=t_repr.unsqueeze(1)).mean()).backward()
        opt.step()

    diseases = [d for d in full_df[full_df["relation"] == "treat"]["target_id"].unique() if d in ent_to_id]
    d_repr = ent_tensor[[ent_to_id[d] for d in diseases]]
    treat_repr = rel_tensor[rel_to_id["treat"]]
    with torch.no_grad():
        scores = interaction(h=vec.unsqueeze(0), r=treat_repr.unsqueeze(0), t=d_repr).squeeze().cpu().numpy()

    df_res = pd.DataFrame({"Drug": drug, "Disease": diseases, "Score": scores})
    drkg_df = drkg_df.groupby("target_id").first().reset_index()
    df_res = df_res.merge(drkg_df[["target_id", "target_name"]], left_on="Disease", right_on="target_id", how="left")
    df_res = df_res[["Drug", "Disease", "target_name", "Score"]]
    df_res = df_res.rename(columns={"target_name": "Disease Name"})
    df_res = df_res.sort_values("Score", ascending=False).reset_index(drop=True)
    df_res["Rank"] = df_res.index + 1
    return df_res


def run_rotate_pipeline(config_path: Path | None = None) -> pd.DataFrame:
    """Run the full RotatE validation or production pipeline from config."""
    config = load_ranking_config(config_path)
    paths = config.get("paths", {})
    mode = config.get("mode", "validation")
    retrain = config.get("retrain_embeddings", False)
    training_cfg = config.get("training", {})
    inference_cfg = config.get("inference", {})
    device = training_cfg.get("device", "cpu")
    drkg_path = PROJECT_ROOT / paths["drkg_graph"]
    novel_path = PROJECT_ROOT / paths["novel_drug"]
    split_dir = EMBEDDINGS_DIR / mode
    results_dir = PROJECT_ROOT / paths["results_dir"]

    print(f"\n=== RotatE Pipeline | mode={mode} | retrain={retrain} ===\n")

    drkg_df = pd.read_parquet(drkg_path)
    drkg_df = drkg_df[drkg_df["target_type"] != "Symptom"]
    drkg_df = drkg_df[drkg_df["source_type"] != "Symptom"]

    if mode == "validation":
        if not retrain and (split_dir / "amnesia_mechanisms.csv").exists():
            train_df = pd.read_parquet(split_dir / "amnesia_train_graph.parquet")
            mechanisms_df = pd.read_csv(split_dir / "amnesia_mechanisms.csv")
            true_indications_df = pd.read_csv(split_dir / "amnesia_true_indications.csv")
            training_loop, tf_production = None, None
        else:
            train_df, mechanisms_df, true_indications_df = create_amnesia_split(
                drkg_df, mode=mode, **config.get("amnesia", {})
            )
            training_loop, tf_production, device = run_RotatE_training(train_df, mode, training_cfg)

        if retrain and training_loop is None:
            training_loop, tf_production, device = run_RotatE_training(train_df, mode, training_cfg)

        return run_ookg_inference(
            training_loop, tf_production, train_df, mechanisms_df, true_indications_df,
            device, mode, inference_cfg, results_dir, drkg_df,
        )

    novel_drug_df = pd.read_parquet(novel_path)
    if retrain:
        run_RotatE_training(drkg_df, mode, training_cfg)
    return predict_novel_drug(
        novel_drug_df, drkg_df, mode, device, paths["drkg_graph"], inference_cfg,
    )


if __name__ == "__main__":
    run_rotate_pipeline()
