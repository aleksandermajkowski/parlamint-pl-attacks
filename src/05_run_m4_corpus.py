#!/usr/bin/env python3
"""
Step 5: Run the winning M4 LLM-as-a-judge model on ALL 30,056 working segments
(reusing any already-scored segments from Stage 3 checkpoint).
Outputs:
  - data/preds_m4_working.parquet
  - data/m4_corpus_stats.json
"""
import argparse
import asyncio
import json
import shutil
from pathlib import Path

import pandas as pd

from openrouter_utils import STRAT_KEYS, classify_rows_async

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="OpenRouter model ID")
    ap.add_argument("--slug", required=True, help="Slug name matching rq1_llm_preds/{slug}.jsonl")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=40)
    args = ap.parse_args()

    working = pd.read_parquet(DATA_DIR / "corpus_working.parquet")
    rows = working[["seg_id", "party_major", "status_resolved", "year", "text"]].to_dict(orient="records")

    ckpt = DATA_DIR / f"m4_working_{args.slug}.jsonl"
    # Seed checkpoint from Stage 3 N=600 run if ckpt doesn't exist yet
    rq1_seed = DATA_DIR / "rq1_llm_preds" / f"{args.slug}.jsonl"
    if not ckpt.exists() and rq1_seed.exists():
        shutil.copy2(rq1_seed, ckpt)
        print(f"Seeded {ckpt.name} from {rq1_seed.name}")

    stats = await classify_rows_async(
        rows,
        model=args.model,
        checkpoint_path=ckpt,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        max_tokens_per_item=125,
    )

    # Load all completed records into clean Parquet aligned to corpus_working
    recs = []
    with open(ckpt, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    df_p = pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")
    df_p.to_parquet(DATA_DIR / "preds_m4_working.parquet", index=False)

    cov = df_p["seg_id"].isin(set(working["seg_id"])).sum()
    out_meta = {
        **stats,
        "slug": args.slug,
        "coverage_n": int(cov),
        "total_working_n": int(len(working)),
        "coverage_pct": round(100.0 * cov / len(working), 2),
        "positive_rates_pct": {k: round(float(df_p[k].mean() * 100), 2) for k in STRAT_KEYS if k in df_p.columns},
    }
    with open(DATA_DIR / "m4_corpus_stats.json", "w", encoding="utf-8") as fh:
        json.dump(out_meta, fh, ensure_ascii=False, indent=2)
    print("Stage 5 COMPLETE:", json.dumps(out_meta, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
