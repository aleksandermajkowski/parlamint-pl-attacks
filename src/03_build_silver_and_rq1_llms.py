#!/usr/bin/env python3
"""
Step 3: Build 3-family adjudicated Silver Reference Benchmark on N=600 gold_sample:
  - Ref Judge A: anthropic/claude-haiku-5.5
  - Ref Judge B: openai/gpt-4.1-mini
  - Tie-breaker C (only on disagreements): google/gemini-3-flash-preview

Also runs ALL 4 distinct budget M4 candidates on the exact same N=600:
  - M4a: qwen/qwen3.7-flash
  - M4b: deepseek/deepseek-v4.1-flash-1017
  - M4c: google/gemini-2.5-flash-lite
  - M4d: openai/gpt-4o-mini

Outputs:
  - data/silver_reference.parquet (final 3-lab adjudicated labels + inter-judge stats)
  - data/rq1_llm_preds/*.jsonl
  - data/silver_meta.json
"""
import asyncio
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score

from openrouter_utils import STRAT_KEYS, classify_rows_async

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
PRED_DIR = DATA_DIR / "rq1_llm_preds"
PRED_DIR.mkdir(exist_ok=True)


def load_jsonl_df(path: Path) -> pd.DataFrame:
    recs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    df = pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")
    return df


async def main():
    gold = pd.read_parquet(DATA_DIR / "gold_sample.parquet")
    rows = gold[["seg_id", "party_major", "status_resolved", "year", "text"]].to_dict(orient="records")
    print(f"Loaded gold_sample: N={len(rows)}")

    cost_log = {}

    # 1. Run Ref Judge A & Ref Judge B in parallel
    ref_a_path = PRED_DIR / "ref_claude_haiku_5_5.jsonl"
    ref_b_path = PRED_DIR / "ref_gpt_4_1_mini.jsonl"
    st_a, st_b = await asyncio.gather(
        classify_rows_async(rows, "anthropic/claude-haiku-5.5", ref_a_path, batch_size=5, concurrency=20),
        classify_rows_async(rows, "openai/gpt-4.1-mini", ref_b_path, batch_size=5, concurrency=20),
    )
    cost_log["ref_claude_haiku_5_5"] = st_a
    cost_log["ref_gpt_4_1_mini"] = st_b

    df_a = load_jsonl_df(ref_a_path).set_index("seg_id")
    df_b = load_jsonl_df(ref_b_path).set_index("seg_id")

    common = gold["seg_id"][gold["seg_id"].isin(df_a.index) & gold["seg_id"].isin(df_b.index)].tolist()
    print(f"Common Ref A & B segments: {len(common)}/{len(gold)}")

    # Compute inter-judge agreement between Ref A & Ref B
    inter_judge = {}
    for k in STRAT_KEYS:
        ya = df_a.loc[common, k].astype(int).values
        yb = df_b.loc[common, k].astype(int).values
        inter_judge[k] = {
            "kappa": round(float(cohen_kappa_score(ya, yb)), 4),
            "agreement_pct": round(float((ya == yb).mean() * 100), 2),
            "f1_a_vs_b": round(float(f1_score(ya, yb, zero_division=0)), 4),
            "pos_rate_a": round(float(ya.mean() * 100), 2),
            "pos_rate_b": round(float(yb.mean() * 100), 2),
        }
    print("Inter-Judge Agreement (Claude Haiku 5.5 vs GPT-4.1-mini):")
    print(json.dumps(inter_judge, indent=2))

    # Find segments where Ref A and Ref B disagree on atk OR >=2 strategies OR target (when both atk=1)
    disagree_ids = []
    for sid in common:
        ra = df_a.loc[sid]
        rb = df_b.loc[sid]
        n_diff = sum(int(ra[k]) != int(rb[k]) for k in STRAT_KEYS)
        tgt_diff = (int(ra["atk"]) == 1 and int(rb["atk"]) == 1 and ra["cel"] != rb["cel"])
        if int(ra["atk"]) != int(rb["atk"]) or n_diff >= 2 or tgt_diff:
            disagree_ids.append(sid)

    print(f"Disagreement segments sent to Tie-breaker C (gemini-3-flash-preview): {len(disagree_ids)}")
    disagree_rows = [r for r in rows if r["seg_id"] in set(disagree_ids)]
    ref_c_path = PRED_DIR / "ref_gemini_3_flash_tiebreak.jsonl"
    st_c = await classify_rows_async(
        disagree_rows, "google/gemini-3-flash-preview", ref_c_path, batch_size=5, concurrency=15
    )
    cost_log["ref_gemini_3_flash_tiebreak"] = st_c
    df_c = load_jsonl_df(ref_c_path).set_index("seg_id") if ref_c_path.exists() and ref_c_path.stat().st_size > 0 else pd.DataFrame()

    # Build adjudicated Silver Reference (majority vote across A, B, C when C exists; else A==B or conservative A/B)
    silver_rows = []
    for sid in common:
        ra = df_a.loc[sid]
        rb = df_b.loc[sid]
        has_c = sid in df_c.index
        rc = df_c.loc[sid] if has_c else None

        rec = {"seg_id": sid, "had_tiebreak": has_c}
        for k in STRAT_KEYS:
            va, vb = int(ra[k]), int(rb[k])
            if va == vb:
                rec[k] = va
            elif has_c:
                vc = int(rc[k])
                rec[k] = 1 if (va + vb + vc) >= 2 else 0
            else:
                # Single-strategy minor disagreement not triggered for tiebreak: conservative intersection (both must agree)
                rec[k] = 0

        if rec["atk"] == 0:
            rec["cel"] = "brak"
            rec["podmiot"] = ""
        else:
            cels = [ra["cel"], rb["cel"]] + ([rc["cel"]] if has_c else [])
            cels_valid = [c for c in cels if c != "brak"]
            # Majority or prefer Claude/Gemini
            if cels_valid:
                rec["cel"] = pd.Series(cels_valid).mode().iloc[0]
            else:
                rec["cel"] = "inne"
            pods = [p for p in ([ra["podmiot"], rb["podmiot"]] + ([rc["podmiot"]] if has_c else [])) if p]
            rec["podmiot"] = pods[0] if pods else ""

        tems = [ra["temat"], rb["temat"]] + ([rc["temat"]] if has_c else [])
        rec["temat_silver"] = pd.Series(tems).mode().iloc[0]
        silver_rows.append(rec)

    silver_df = gold.merge(pd.DataFrame(silver_rows), on="seg_id", how="inner")
    silver_df.to_parquet(DATA_DIR / "silver_reference.parquet", index=False)
    print(f"Saved data/silver_reference.parquet (N={len(silver_df)}, atk_rate={silver_df['atk'].mean()*100:.1f}%)")

    # 2. Now run ALL 4 distinct cheap M4 candidate models on N=600 in parallel!
    m4_models = [
        ("m4_qwen3_7_flash", "qwen/qwen3.7-flash"),
        ("m4_deepseek_v4_1_flash", "deepseek/deepseek-v4.1-flash-1017"),
        ("m4_gemini_2_5_flash_lite", "google/gemini-2.5-flash-lite"),
        ("m4_gpt_4o_mini", "openai/gpt-4o-mini"),
    ]
    tasks = [
        classify_rows_async(rows, mid, PRED_DIR / f"{slug}.jsonl", batch_size=6, concurrency=20)
        for slug, mid in m4_models
    ]
    m4_stats = await asyncio.gather(*tasks)
    for (slug, _), st in zip(m4_models, m4_stats):
        cost_log[slug] = st

    total_cost = sum(v["cost_usd"] for v in cost_log.values())
    meta = {
        "n_silver": int(len(silver_df)),
        "n_tiebreak": int(len(disagree_ids)),
        "inter_judge_refA_vs_refB": inter_judge,
        "silver_positive_rates_pct": {k: round(float(silver_df[k].mean() * 100), 2) for k in STRAT_KEYS},
        "cost_log": cost_log,
        "total_stage3_cost_usd": round(total_cost, 4),
    }
    with open(DATA_DIR / "silver_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"Stage 3 complete! Total OpenRouter cost so far: ${total_cost:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
