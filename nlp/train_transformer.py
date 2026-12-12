"""Phase 6 : Fine-tuning Transformer (CamemBERT) et étude d'ablation A/B/C."""

from __future__ import annotations

import copy
import json
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from nlp.preprocess import normalize
from nlp.retrieval_semantic import DEFAULT_SEMANTIC_MODEL
from nlp.splits import SPLITS_PATH, create_frozen_splits, load_classification_dataframe
from nlp.utils import ROOT_DIR, get_process_rss_mb, get_runtime_metadata, set_global_seed

CHECKPOINT = "camembert-base"
REPORT_PATH = ROOT_DIR / "reports" / "phase6_ablation.json"
FIG_PATH = ROOT_DIR / "reports" / "figures" / "phase6_ablation.png"
MODEL_DIR = ROOT_DIR / "artifacts" / "camembert_classifier"


class QuestionDataset(Dataset):
    """Dataset PyTorch minimal pour la classification de questions."""

    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def eval_classification(y_true: list[int], y_pred: list[int]) -> dict:
    """Calcule les métriques de classification multiclasses."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
    }


def run_tfidf_baseline(train_texts, train_y, val_texts, val_y, test_texts, test_y) -> dict:
    """Variante (A) : TF-IDF + LinearSVC."""
    best_c, best_val = 1.0, -1.0
    for c in (0.25, 0.5, 1.0, 2.0):
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", LinearSVC(C=c, class_weight="balanced", random_state=42, max_iter=3000)),
        ])
        pipe.fit(train_texts, train_y)
        val_f1 = f1_score(val_y, pipe.predict(val_texts), average="macro", zero_division=0)
        if val_f1 > best_val:
            best_val = val_f1
            best_c = c

    t0 = time.perf_counter()
    final_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LinearSVC(C=best_c, class_weight="balanced", random_state=42, max_iter=3000)),
    ])
    final_pipe.fit(train_texts + val_texts, train_y + val_y)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = final_pipe.predict(test_texts).tolist()
    inf_ms = ((time.perf_counter() - t1) * 1000) / max(len(test_texts), 1)

    return {
        "variant": "(A) TF-IDF + LinearSVC",
        "best_val_f1_macro": round(float(best_val), 4),
        "selected_C": best_c,
        "train_time_s": round(train_s, 4),
        "inference_ms_per_query": round(inf_ms, 3),
        "test_metrics": eval_classification(test_y, preds),
    }


def run_frozen_embeddings_baseline(
    train_texts, train_y, val_texts, val_y, test_texts, test_y
) -> dict:
    """Variante (B) : Embeddings multilingues figés + LogisticRegression."""
    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(DEFAULT_SEMANTIC_MODEL)
    t0 = time.perf_counter()
    X_tr = encoder.encode(train_texts, normalize_embeddings=True, show_progress_bar=False)
    X_va = encoder.encode(val_texts, normalize_embeddings=True, show_progress_bar=False)

    best_c, best_val = 1.0, -1.0
    for c in (0.5, 1.0, 2.0, 5.0):
        clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr, train_y)
        val_f1 = f1_score(val_y, clf.predict(X_va), average="macro", zero_division=0)
        if val_f1 > best_val:
            best_val = val_f1
            best_c = c

    clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(np.vstack([X_tr, X_va]), train_y + val_y)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_te = encoder.encode(test_texts, normalize_embeddings=True, show_progress_bar=False)
    preds = clf.predict(X_te).tolist()
    inf_ms = ((time.perf_counter() - t1) * 1000) / max(len(test_texts), 1)

    return {
        "variant": "(B) Embeddings figés + LogReg",
        "encoder_model": DEFAULT_SEMANTIC_MODEL,
        "best_val_f1_macro": round(float(best_val), 4),
        "selected_C": best_c,
        "train_time_s": round(train_s, 4),
        "inference_ms_per_query": round(inf_ms, 3),
        "test_metrics": eval_classification(test_y, preds),
    }


def run_frozen_camembert_baseline(
    tokenizer,
    train_texts: list[str],
    train_y: list[int],
    val_texts: list[str],
    val_y: list[int],
    test_texts: list[str],
    test_y: list[int],
    max_length: int = 128,
) -> dict:
    """Variante (C0) : Représentations CLS CamemBERT figées + LogisticRegression."""
    base_model = AutoModel.from_pretrained(CHECKPOINT)
    base_model.eval()

    def encode_cls(texts: list[str]) -> np.ndarray:
        enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            out = base_model(**enc).last_hidden_state[:, 0, :].numpy()
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out / norms

    t0 = time.perf_counter()
    X_tr = encode_cls(train_texts)
    X_va = encode_cls(val_texts)

    best_c, best_val = 1.0, -1.0
    for c in (0.5, 1.0, 2.0, 5.0):
        clf = LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(X_tr, train_y)
        val_f1 = f1_score(val_y, clf.predict(X_va), average="macro", zero_division=0)
        if val_f1 > best_val:
            best_val = val_f1
            best_c = c

    clf = LogisticRegression(C=best_c, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(np.vstack([X_tr, X_va]), train_y + val_y)
    train_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    X_te = encode_cls(test_texts)
    preds = clf.predict(X_te).tolist()
    inf_ms = ((time.perf_counter() - t1) * 1000) / max(len(test_texts), 1)

    return {
        "variant": "(C0) CamemBERT figé + LogReg",
        "best_val_f1_macro": round(float(best_val), 4),
        "selected_C": best_c,
        "train_time_s": round(train_s, 3),
        "inference_ms_per_query": round(inf_ms, 2),
        "test_metrics": eval_classification(test_y, preds),
    }


def train_camembert_once(
    tokenizer,
    train_texts: list[str],
    train_y: list[int],
    val_texts: list[str],
    val_y: list[int],
    test_texts: list[str],
    test_y: list[int],
    num_labels: int,
    max_length: int = 128,
    epochs: int = 6,
    lr: float = 5e-5,
    seed: int = 42,
    save_model: bool = False,
) -> dict:
    """Fine-tune CamemBERT (tête + dernières couches sur CPU) avec early stopping sur val."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    va_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    te_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

    tr_loader = DataLoader(QuestionDataset(tr_enc, train_y), batch_size=8, shuffle=True)
    va_loader = DataLoader(QuestionDataset(va_enc, val_y), batch_size=8, shuffle=False)
    te_loader = DataLoader(QuestionDataset(te_enc, test_y), batch_size=8, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=num_labels)

    # Sur CPU et petit corpus (N=30 en train), geler les 8 premières couches réduit
    # le surapprentissage et accélère le fine-tuning tout en adaptant les 4 couches hautes + tête.
    for name, param in model.named_parameters():
        if name.startswith("roberta.embeddings") or any(
            name.startswith(f"roberta.encoder.layer.{idx}.") for idx in range(8)
        ):
            param.requires_grad = False

    model.to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    counts = np.bincount(train_y, minlength=num_labels).astype(np.float32)
    counts[counts == 0] = 1.0
    weights = len(train_y) / (num_labels * counts)
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" in n]
    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and "classifier" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr},
            {"params": head_params, "lr": lr * 6.0},
        ],
        weight_decay=0.01,
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 3
    no_improve = 0
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            optimizer.zero_grad()
            labels_t = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            loss = criterion(logits, labels_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        model.eval()
        val_preds, val_true = [], []
        val_loss = 0.0
        with torch.no_grad():
            for batch in va_loader:
                labels_t = batch.pop("labels").to(device)
                inputs = {k: v.to(device) for k, v in batch.items()}
                logits = model(**inputs).logits
                val_loss += float(criterion(logits, labels_t).item())
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                val_true.extend(labels_t.cpu().tolist())

        val_f1 = float(f1_score(val_true, val_preds, average="macro", zero_division=0))
        ep_info = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(len(tr_loader), 1), 4),
            "val_loss": round(val_loss / max(len(va_loader), 1), 4),
            "val_f1_macro": round(val_f1, 4),
        }
        history.append(ep_info)
        print(f"  [seed={seed} len={max_length}] Epoch {epoch}/{epochs} -> {ep_info}", flush=True)

        if val_f1 > best_val_f1 or (val_f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)
    model.eval()

    if save_model:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)

    test_preds = []
    t1 = time.perf_counter()
    with torch.no_grad():
        for batch in te_loader:
            batch.pop("labels")
            inputs = {k: v.to(device) for k, v in batch.items()}
            logits = model(**inputs).logits
            test_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    inf_ms = ((time.perf_counter() - t1) * 1000) / max(len(test_texts), 1)

    return {
        "seed": seed,
        "max_length": max_length,
        "epochs_ran": len(history),
        "best_val_f1_macro": round(best_val_f1, 4),
        "train_time_s": round(train_s, 2),
        "inference_ms_per_query": round(inf_ms, 2),
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "test_metrics": eval_classification(test_y, test_preds),
        "history": history,
    }


def save_ablation_plot(summary_rows: list[dict]) -> None:
    """Trace Macro-F1 et temps d'entraînement pour l'étude d'ablation A/B/C."""
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in summary_rows]
    f1s = [r["f1_macro"] for r in summary_rows]
    times = [r["train_time_s"] for r in summary_rows]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    colors = ["#286FA8", "#2A9D8F", "#6C757D", "#E76F51", "#F4A261"][:len(names)]

    axes[0].bar(names, f1s, color=colors)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Macro-F1 (test gelé)")
    axes[0].set_title("Ablation A / B / C (split groupé par passage_id)")
    axes[0].tick_params(axis="x", rotation=18)

    axes[1].bar(names, times, color=colors)
    axes[1].set_ylabel("Temps d'entraînement (s, CPU)")
    axes[1].set_title("Coût d'entraînement (CPU)")
    axes[1].tick_params(axis="x", rotation=18)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150)
    plt.close(fig)


def main():
    print("===== PHASE 6 : TRANSFORMER (CAMEMBERT) & ABLATION A/B/C =====", flush=True)
    df = load_classification_dataframe()
    if SPLITS_PATH.exists():
        splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    else:
        splits = create_frozen_splits(df, target_col="type_grouped", seed=42, save=True)

    labels = sorted(df["type_grouped"].unique().tolist())
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    q_to_row = df.set_index("question_id")

    grp = splits["grouped_by_passage_id"]
    train_texts = q_to_row.loc[grp["train_qids"]]["question"].tolist()
    val_texts = q_to_row.loc[grp["val_qids"]]["question"].tolist()
    test_texts = q_to_row.loc[grp["test_qids"]]["question"].tolist()

    train_y = [label2id[v] for v in q_to_row.loc[grp["train_qids"]]["type_grouped"].tolist()]
    val_y = [label2id[v] for v in q_to_row.loc[grp["val_qids"]]["type_grouped"].tolist()]
    test_y = [label2id[v] for v in q_to_row.loc[grp["test_qids"]]["type_grouped"].tolist()]

    # (A) TF-IDF + LinearSVC
    res_a = run_tfidf_baseline(train_texts, train_y, val_texts, val_y, test_texts, test_y)
    print(f"(A) TF-IDF + LinearSVC       | Macro-F1={res_a['test_metrics']['f1_macro']:.4f} | t={res_a['train_time_s']:.3f}s", flush=True)

    # (B) Embeddings figés + LogReg
    res_b = run_frozen_embeddings_baseline(train_texts, train_y, val_texts, val_y, test_texts, test_y)
    print(f"(B) Embeddings + LogReg      | Macro-F1={res_b['test_metrics']['f1_macro']:.4f} | t={res_b['train_time_s']:.3f}s", flush=True)

    # (C0) CamemBERT figé + LogReg
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    res_c0 = run_frozen_camembert_baseline(tokenizer, train_texts, train_y, val_texts, val_y, test_texts, test_y)
    print(f"(C0) CamemBERT figé + LogReg | Macro-F1={res_c0['test_metrics']['f1_macro']:.4f} | t={res_c0['train_time_s']:.3f}s", flush=True)

    # (C1) CamemBERT fine-tuné partiel (top-4 couches + tête, 2 graines)
    cam_runs = []
    for i, seed in enumerate((42, 123)):
        run_res = train_camembert_once(
            tokenizer,
            train_texts, train_y,
            val_texts, val_y,
            test_texts, test_y,
            num_labels=len(labels),
            max_length=128,
            epochs=6,
            lr=5e-5,
            seed=seed,
            save_model=False,
        )
        cam_runs.append(run_res)
        print(
            f"(C1) CamemBERT FT (seed={seed}) | Macro-F1={run_res['test_metrics']['f1_macro']:.4f} | "
            f"epochs={run_res['epochs_ran']} | t={run_res['train_time_s']:.2f}s",
            flush=True,
        )

    # (C2) Ablation troncature courte max_length=32
    cam_short = train_camembert_once(
        tokenizer,
        train_texts, train_y,
        val_texts, val_y,
        test_texts, test_y,
        num_labels=len(labels),
        max_length=32,
        epochs=6,
        lr=5e-5,
        seed=42,
        save_model=False,
    )
    print(f"(C2) CamemBERT FT max_len=32 | Macro-F1={cam_short['test_metrics']['f1_macro']:.4f} | t={cam_short['train_time_s']:.2f}s", flush=True)

    cam_f1s = [r["test_metrics"]["f1_macro"] for r in cam_runs]
    cam_accs = [r["test_metrics"]["accuracy"] for r in cam_runs]

    summary_rows = [
        {"name": "(A) TF-IDF+SVC", "f1_macro": res_a["test_metrics"]["f1_macro"], "train_time_s": res_a["train_time_s"]},
        {"name": "(B) Emb.+LogReg", "f1_macro": res_b["test_metrics"]["f1_macro"], "train_time_s": res_b["train_time_s"]},
        {"name": "(C0) CamemBERT figé", "f1_macro": res_c0["test_metrics"]["f1_macro"], "train_time_s": res_c0["train_time_s"]},
        {"name": "(C1) CamemBERT FT", "f1_macro": round(statistics.mean(cam_f1s), 4), "train_time_s": round(statistics.mean(r["train_time_s"] for r in cam_runs), 2)},
        {"name": "(C2) CamemBERT len32", "f1_macro": cam_short["test_metrics"]["f1_macro"], "train_time_s": cam_short["train_time_s"]},
    ]
    save_ablation_plot(summary_rows)

    report = {
        "metadata": {
            **get_runtime_metadata(seed=42),
            "transformer_checkpoint": CHECKPOINT,
            "transformer_license": "MIT",
            "rss_mb": get_process_rss_mb(),
        },
        "labels": labels,
        "ablation_A_tfidf_linearsvc": res_a,
        "ablation_B_frozen_embeddings": res_b,
        "ablation_C0_frozen_camembert": res_c0,
        "ablation_C1_camembert_finetuned_runs": cam_runs,
        "ablation_C1_camembert_summary": {
            "f1_macro_mean": round(statistics.mean(cam_f1s), 4),
            "f1_macro_std": round(statistics.stdev(cam_f1s), 4) if len(cam_f1s) > 1 else 0.0,
            "accuracy_mean": round(statistics.mean(cam_accs), 4),
        },
        "ablation_C2_short_maxlen32": cam_short,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapport d'ablation sauvegardé : {REPORT_PATH} et {FIG_PATH}", flush=True)


if __name__ == "__main__":
    main()
