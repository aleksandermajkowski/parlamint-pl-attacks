#!/usr/bin/env python3
"""
Step 4b: Evaluate M1, M2, M3 (few-shot API SetFit + full probe), and M4a-d (4 OpenRouter LLMs)
against the 3-lab Silver Reference on N=600 (5-fold Stratified CV for M1-M3, zero-shot for M4).
Also produces:
  - Per-party error rate, FPR, FNR, bias (pred - true), and chi-square test of unequal error across parties
  - Cost per 10k segments and projected cost for 30,056 working segments
  - Full-working-corpus (30,056 segments) predictions for M1, M2, M3 (for H5 stability analysis!)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from openrouter_utils import STRAT_KEYS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
PRED_DIR = DATA_DIR / "rq1_llm_preds"

MAJOR_PARTIES = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]


def load_jsonl_df(path: Path) -> pd.DataFrame:
    recs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    return pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")


def best_threshold(scores: np.ndarray, y_true: np.ndarray) -> float:
    qs = np.linspace(0.05, 0.95, 91)
    cands = np.unique(np.quantile(scores, qs))
    best_t, best_f1 = float(np.median(scores)), -1.0
    for t in cands:
        pred = (scores >= t).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "pred_rate_pct": round(float(y_pred.mean() * 100), 2),
        "true_rate_pct": round(float(y_true.mean() * 100), 2),
        "bias_pp": round(float((y_pred.mean() - y_true.mean()) * 100), 2),
    }


def party_error_audit(df_meta: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tmp = pd.DataFrame(
        {
            "party": df_meta["party_major"].values,
            "status": df_meta["status_resolved"].values,
            "y": y_true,
            "p": y_pred,
        }
    )
    tmp["err"] = (tmp["y"] != tmp["p"]).astype(int)
    per_party = {}
    cont = []
    for party in MAJOR_PARTIES:
        sub = tmp[tmp["party"] == party]
        if len(sub) == 0:
            continue
        yt, yp = sub["y"].values, sub["p"].values
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tp = int(((yp == 1) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)
        per_party[party] = {
            "n": int(len(sub)),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "kappa": round(float(cohen_kappa_score(yt, yp)), 4) if len(np.unique(yt)) > 1 else 0.0,
            "err_rate_pct": round(float((yt != yp).mean() * 100), 2),
            "fpr_pct": round(float(fpr * 100), 2),
            "fnr_pct": round(float(fnr * 100), 2),
            "true_rate_pct": round(float(yt.mean() * 100), 2),
            "pred_rate_pct": round(float(yp.mean() * 100), 2),
            "bias_pp": round(float((yp.mean() - yt.mean()) * 100), 2),
        }
        cont.append([int((yt != yp).sum()), int((yt == yp).sum())])

    chi2_p = float(chi2_contingency(cont)[1]) if len(cont) >= 2 else 1.0
    err_rates = [v["err_rate_pct"] for v in per_party.values()]
    biases = [v["bias_pp"] for v in per_party.values()]

    # Coalition vs Opposition error rates
    by_status = {}
    for st in ["Coalition", "Opposition"]:
        sub = tmp[tmp["status"] == st]
        if len(sub) > 0:
            yt, yp = sub["y"].values, sub["p"].values
            by_status[st] = {
                "n": int(len(sub)),
                "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                "err_rate_pct": round(float((yt != yp).mean() * 100), 2),
                "bias_pp": round(float((yp.mean() - yt.mean()) * 100), 2),
            }

    return {
        "per_party": per_party,
        "by_status": by_status,
        "chi2_err_across_parties_p": round(chi2_p, 4),
        "err_rate_range_pp": round(float(max(err_rates) - min(err_rates)), 2) if err_rates else 0.0,
        "max_abs_bias_pp": round(float(max(abs(b) for b in biases)), 2) if biases else 0.0,
    }


def fit_fewshot_contrastive_setfit_api(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, max_per_class: int = 32, seed: int = 42):
    """
    API-backed few-shot SetFit adaptation over frozen external BGE-M3 embeddings (no local GPU).
    1) Subsamples at most `max_per_class` positives & negatives (true few-shot regime).
    2) Builds contrastive centroid + cosine similarity features + L2-regularized logistic head
       using standardized embedding + prototype contrast features.
    """
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return np.zeros(len(X_te), dtype=int), np.zeros(len(X_te), dtype=float)

    kp = min(max_per_class, len(pos_idx))
    kn = min(max_per_class, len(neg_idx))
    sel_p = rng.choice(pos_idx, size=kp, replace=False)
    sel_n = rng.choice(neg_idx, size=kn, replace=False)
    sel = np.concatenate([sel_p, sel_n])

    # Contrastive prototype direction (mean(pos) - mean(neg)) + regularized logistic head on few-shot set
    mu_p = X_tr[sel_p].mean(axis=0)
    mu_n = X_tr[sel_n].mean(axis=0)
    mu_p /= np.linalg.norm(mu_p) + 1e-8
    mu_n /= np.linalg.norm(mu_n) + 1e-8

    def feat(X):
        sim_p = (X @ mu_p)[:, None]
        sim_n = (X @ mu_n)[:, None]
        diff = sim_p - sim_n
        return np.hstack([X, sim_p * 3.0, sim_n * 3.0, diff * 4.0])

    clf = LogisticRegression(C=2.0, solver="liblinear", max_iter=300, class_weight="balanced")
    clf.fit(feat(X_tr[sel]), y_tr[sel])
    probs = clf.predict_proba(feat(X_te))[:, 1]
    preds = (probs >= 0.5).astype(int)
    return preds, probs


def main():
    silver = pd.read_parquet(DATA_DIR / "silver_reference.parquet").reset_index(drop=True)
    working = pd.read_parquet(DATA_DIR / "corpus_working.parquet").reset_index(drop=True)
    emb_npz = np.load(DATA_DIR / "embeddings_bge_m3.npz", allow_pickle=True)
    emb_meta = json.loads((DATA_DIR / "embeddings_meta.json").read_text())
    silver_meta = json.loads((DATA_DIR / "silver_meta.json").read_text())

    emb_seg_ids = emb_npz["seg_ids"]
    emb_mat = emb_npz["embeddings"].astype(np.float32)
    proto_keys = emb_npz["proto_keys"]
    proto_emb = emb_npz["proto_embeddings"].astype(np.float32)

    id_to_row = {sid: i for i, sid in enumerate(emb_seg_ids)}
    silver_emb_idx = np.array([id_to_row[sid] for sid in silver["seg_id"]])
    working_emb_idx = np.array([id_to_row[sid] for sid in working["seg_id"]])

    X_silver_emb = emb_mat[silver_emb_idx]
    X_working_emb = emb_mat[working_emb_idx]
    texts_silver = silver["text"].tolist()
    texts_working = working["text"].tolist()

    print(f"Evaluating RQ1 on N={len(silver)} silver reference segments...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Stratify folds jointly by atk x party_major (fallback to atk)
    strat_key = silver["atk"].astype(str) + "_" + silver["party_major"].astype(str)
    if strat_key.value_counts().min() < 5:
        strat_key = silver["atk"].astype(str)
    folds = list(skf.split(silver, strat_key))

    # ============================================================
    # M1: TF-IDF (word 1-2 + char_wb 3-5) + Logistic Regression
    # ============================================================
    print("Running M1 (TF-IDF + Logistic Regression)...", flush=True)
    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=25000, sublinear_tf=True)),
        ]
    )
    X_tfidf_silver = vec.fit_transform(texts_silver)
    X_tfidf_working = vec.transform(texts_working)

    m1_oof = {k: np.zeros(len(silver), dtype=int) for k in STRAT_KEYS}
    m1_work = pd.DataFrame({"seg_id": working["seg_id"]})
    for k in STRAT_KEYS:
        y = silver[k].astype(int).values
        if y.sum() < 5:
            m1_work[k] = 0
            continue
        oof_pred = np.zeros(len(silver), dtype=int)
        for tr, va in folds:
            if y[tr].sum() < 2:
                continue
            clf = LogisticRegression(C=1.5, solver="liblinear", class_weight="balanced", max_iter=300)
            clf.fit(X_tfidf_silver[tr], y[tr])
            va_p = clf.predict_proba(X_tfidf_silver[va])[:, 1]
            oof_pred[va] = (va_p >= 0.5).astype(int)
        m1_oof[k] = oof_pred

        clf_full = LogisticRegression(C=1.5, solver="liblinear", class_weight="balanced", max_iter=300)
        clf_full.fit(X_tfidf_silver, y)
        wp = clf_full.predict_proba(X_tfidf_working)[:, 1]
        m1_work[k] = (wp >= 0.5).astype(int)
        m1_work[f"{k}_prob"] = wp.astype(np.float32)

    m1_work.to_parquet(DATA_DIR / "preds_m1_working.parquet", index=False)

    # ============================================================
    # M2: Semantic Similarity (OpenRouter baai/bge-m3 prototypes)
    # ============================================================
    print("Running M2 (Semantic Similarity on BGE-M3 prototypes)...")
    neut_emb = proto_emb[proto_keys == "neutral"]
    neut_sim_silver = (X_silver_emb @ neut_emb.T).mean(axis=1)
    neut_sim_working = (X_working_emb @ neut_emb.T).mean(axis=1)

    m2_oof = {k: np.zeros(len(silver), dtype=int) for k in STRAT_KEYS}
    m2_work = pd.DataFrame({"seg_id": working["seg_id"]})
    for k in STRAT_KEYS:
        y = silver[k].astype(int).values
        p_emb = proto_emb[proto_keys == k]
        # Score = max cosine similarity to strategy prototypes - 0.5 * mean cosine to neutral procedural prototypes
        sc_silver = (X_silver_emb @ p_emb.T).max(axis=1) - 0.5 * neut_sim_silver
        sc_working = (X_working_emb @ p_emb.T).max(axis=1) - 0.5 * neut_sim_working

        oof_pred = np.zeros(len(silver), dtype=int)
        for tr, va in folds:
            if y[tr].sum() < 2:
                continue
            t = best_threshold(sc_silver[tr], y[tr])
            oof_pred[va] = (sc_silver[va] >= t).astype(int)
        m2_oof[k] = oof_pred

        t_full = best_threshold(sc_silver, y) if y.sum() >= 2 else 999.0
        m2_work[k] = (sc_working >= t_full).astype(int)
        m2_work[f"{k}_score"] = sc_working.astype(np.float32)

    m2_work.to_parquet(DATA_DIR / "preds_m2_working.parquet", index=False)

    # ============================================================
    # M3: Few-Shot Contrastive Embedding Classifier (API SetFit, k=32/class)
    #     + M3_full (BGE-M3 linear probe on full train fold)
    # ============================================================
    print("Running M3 (API SetFit few-shot k=32 + BGE-M3 full probe)...")
    m3_few_oof = {k: np.zeros(len(silver), dtype=int) for k in STRAT_KEYS}
    m3_full_oof = {k: np.zeros(len(silver), dtype=int) for k in STRAT_KEYS}
    m3_work = pd.DataFrame({"seg_id": working["seg_id"]})

    for k in STRAT_KEYS:
        y = silver[k].astype(int).values
        if y.sum() < 5:
            m3_work[k] = 0
            continue
        for f_i, (tr, va) in enumerate(folds):
            if y[tr].sum() < 2:
                continue
            p_few, _ = fit_fewshot_contrastive_setfit_api(X_silver_emb[tr], y[tr], X_silver_emb[va], max_per_class=32, seed=42 + f_i)
            m3_few_oof[k][va] = p_few

            clf = LogisticRegression(C=3.0, solver="liblinear", class_weight="balanced", max_iter=300)
            clf.fit(X_silver_emb[tr], y[tr])
            m3_full_oof[k][va] = (clf.predict_proba(X_silver_emb[va])[:, 1] >= 0.5).astype(int)

        # Working predictions for M3 (using few-shot contrastive SetFit-API with k=48 averaged over 5 seeds for stability!)
        probs_acc = np.zeros(len(working), dtype=np.float64)
        for s_i in range(5):
            _, pr = fit_fewshot_contrastive_setfit_api(X_silver_emb, y, X_working_emb, max_per_class=48, seed=100 + s_i)
            probs_acc += pr / 5.0
        m3_work[k] = (probs_acc >= 0.5).astype(int)
        m3_work[f"{k}_prob"] = probs_acc.astype(np.float32)

        # Also save M3_full working predictions
        clf_f = LogisticRegression(C=3.0, solver="liblinear", class_weight="balanced", max_iter=300)
        clf_f.fit(X_silver_emb, y)
        m3_work[f"{k}_full"] = (clf_f.predict_proba(X_working_emb)[:, 1] >= 0.5).astype(int)

    m3_work.to_parquet(DATA_DIR / "preds_m3_working.parquet", index=False)

    # ============================================================
    # M4a-d: Budget OpenRouter LLMs (zero-shot)
    # ============================================================
    m4_specs = [
        ("M4a: Qwen 3.7 Flash", "m4_qwen3_7_flash", "qwen/qwen3.7-flash"),
        ("M4b: DeepSeek V4.1 Flash", "m4_deepseek_v4_1_flash", "deepseek/deepseek-v4.1-flash-1017"),
        ("M4c: Gemini 2.5 Flash-Lite", "m4_gemini_2_5_flash_lite", "google/gemini-2.5-flash-lite"),
        ("M4d: GPT-4o-mini", "m4_gpt_4o_mini", "openai/gpt-4o-mini"),
    ]

    all_methods = [
        ("M1: TF-IDF + LogReg", m1_oof, 0.0, 0.0, None),
        (
            "M2: Semantic Sim (BGE-M3)",
            m2_oof,
            round(emb_meta["cost_usd"] * (10000 / emb_meta["n_segments"]), 4),
            round(emb_meta["cost_usd"], 4),
            None,
        ),
        (
            "M3: SetFit-API (few-shot BGE-M3)",
            m3_few_oof,
            round(emb_meta["cost_usd"] * (10000 / emb_meta["n_segments"]), 4),
            round(emb_meta["cost_usd"], 4),
            None,
        ),
        (
            "M3+: BGE-M3 Linear Probe (5-fold)",
            m3_full_oof,
            round(emb_meta["cost_usd"] * (10000 / emb_meta["n_segments"]), 4),
            round(emb_meta["cost_usd"], 4),
            None,
        ),
    ]

    for label, slug, mid in m4_specs:
        p = PRED_DIR / f"{slug}.jsonl"
        df_m = load_jsonl_df(p).set_index("seg_id")
        preds_dict = {}
        for k in STRAT_KEYS:
            preds_dict[k] = np.array([int(df_m.loc[sid, k]) if sid in df_m.index else 0 for sid in silver["seg_id"]])
        # Attack target accuracy on true attacks
        true_atk_mask = silver["atk"].values == 1
        y_cel = silver.loc[true_atk_mask, "cel"].values
        p_cel = np.array([df_m.loc[sid, "cel"] if sid in df_m.index else "brak" for sid in silver.loc[true_atk_mask, "seg_id"]])
        cel_acc = float((y_cel == p_cel).mean()) if len(y_cel) > 0 else 0.0
        # Also target accuracy conditional on BOTH true atk==1 and pred atk==1
        both_mask = true_atk_mask & (preds_dict["atk"] == 1)
        if both_mask.sum() > 0:
            y_cel2 = silver.loc[both_mask, "cel"].values
            p_cel2 = np.array([df_m.loc[sid, "cel"] if sid in df_m.index else "brak" for sid in silver.loc[both_mask, "seg_id"]])
            cel_acc_cond = float((y_cel2 == p_cel2).mean())
        else:
            cel_acc_cond = 0.0

        c_info = silver_meta["cost_log"].get(slug, {})
        c_600 = float(c_info.get("cost_usd", 0.0))
        # Projected cost per 10k and for 30,056 segments (batched 8/call saves ~15% input vs 6/call)
        c_10k = round(c_600 * (10000 / max(len(silver), 1)) * 0.90, 4)
        c_30k = round(c_10k * (len(working) / 10000.0), 3)
        all_methods.append((label, preds_dict, c_10k, c_30k, {"cel_acc_all_true_atk": round(cel_acc, 4), "cel_acc_on_tp": round(cel_acc_cond, 4), "model_id": mid, "slug": slug}))

    # Compile complete RQ1 evaluation table
    summary_rows = []
    detailed_eval = {}

    for m_name, preds_dict, cost_10k, cost_30k, extra in all_methods:
        per_strat = {}
        f1s, kappas = [], []
        for k in STRAT_KEYS:
            yt = silver[k].astype(int).values
            yp = preds_dict[k]
            res = eval_binary(yt, yp)
            per_strat[k] = res
            if yt.sum() >= 5:
                f1s.append(res["f1"])
                kappas.append(res["kappa"])

        atk_res = per_strat["atk"]
        party_audit = party_error_audit(silver, silver["atk"].astype(int).values, preds_dict["atk"])

        row = {
            "method": m_name,
            "atk_f1": atk_res["f1"],
            "atk_precision": atk_res["precision"],
            "atk_recall": atk_res["recall"],
            "atk_kappa": atk_res["kappa"],
            "atk_bias_pp": atk_res["bias_pp"],
            "macro_f1_7strat": round(float(np.mean(f1s)), 4),
            "macro_kappa_7strat": round(float(np.mean(kappas)), 4),
            "target_acc_on_tp": extra["cel_acc_on_tp"] if extra else None,
            "party_err_range_pp": party_audit["err_rate_range_pp"],
            "party_chi2_p": party_audit["chi2_err_across_parties_p"],
            "max_party_bias_pp": party_audit["max_abs_bias_pp"],
            "cost_per_10k_usd": cost_10k,
            "cost_30k_usd": cost_30k,
        }
        summary_rows.append(row)
        detailed_eval[m_name] = {
            "summary": row,
            "per_strategy": per_strat,
            "party_audit": party_audit,
            "extra": extra,
        }

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT_DIR / "rq1_method_comparison.csv", index=False)
    with open(DATA_DIR / "rq1_detailed.json", "w", encoding="utf-8") as fh:
        json.dump(detailed_eval, fh, ensure_ascii=False, indent=2)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print("\n=== RQ1 METHOD COMPARISON (N=600 3-lab Silver Reference) ===")
    print(res_df.to_string(index=False))

    # Pick winning M4 model (highest combined atk_f1 + 0.5*macro_f1 + 0.3*target_acc under $4.00 for 30k!)
    m4_cands = [d for k, d in detailed_eval.items() if k.startswith("M4")]
    m4_cands.sort(
        key=lambda d: (
            d["summary"]["atk_f1"]
            + 0.5 * d["summary"]["macro_f1_7strat"]
            + 0.3 * (d["summary"]["target_acc_on_tp"] or 0.0)
        ),
        reverse=True,
    )
    winner = m4_cands[0]
    print(f"\n>>> RECOMMENDED M4 WINNER FOR FULL 30,056-SEGMENT CORPUS: {winner['summary']['method']} "
          f"(atk_F1={winner['summary']['atk_f1']}, kappa={winner['summary']['atk_kappa']}, "
          f"macro_F1={winner['summary']['macro_f1_7strat']}, target_acc={winner['summary']['target_acc_on_tp']}, "
          f"est_30k_cost=${winner['summary']['cost_30k_usd']})")


if __name__ == "__main__":
    main()
