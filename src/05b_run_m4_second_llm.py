#!/usr/bin/env python3
"""
Step 5b: Run ultra-cheap runner-up LLM (qwen/qwen3.7-flash, ~$0.55 total) on ALL 30,056 segments
so H5 stability analysis compares BOTH budget LLM families (Qwen 3.7 Flash & DeepSeek V4.1 Flash)
alongside M1 (TF-IDF), M2 (Semantic Sim), and M3 (SetFit-API) on the exact same 29,646 corpus!
"""
import asyncio
import json
import shutil
from pathlib import Path

import pandas as pd

from openrouter_utils import STRAT_KEYS, classify_rows_async

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


async def main():
    model = "qwen/qwen3.7-flash"
    slug = "m4_qwen3_7_flash"
    working = pd.read_parquet(DATA_DIR / "corpus_working.parquet")
    rows = working[["seg_id", "party_major", "status_resolved", "year", "text"]].to_dict(orient="records")

    ckpt = DATA_DIR / f"m4_working_{slug}.jsonl"
    rq1_seed = DATA_DIR / "rq1_llm_preds" / f"{slug}.jsonl"
    if not ckpt.exists() and rq1_seed.exists():
        shutil.copy2(rq1_seed, ckpt)
        print(f"Seeded {ckpt.name} from {rq1_seed.name}")

    stats = await classify_rows_async(
        rows,
        model=model,
        checkpoint_path=ckpt,
        batch_size=8,
        concurrency=45,
        max_tokens_per_item=125,
    )

    recs = []
    with open(ckpt, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    df_p = pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")
    df_p.to_parquet(DATA_DIR / "preds_m4a_qwen_working.parquet", index=False)

    out_meta = {
        **stats,
        "slug": slug,
        "coverage_n": int(df_p["seg_id"].isin(set(working["seg_id"])).sum()),
        "total_working_n": int(len(working)),
        "positive_rates_pct": {k: round(float(df_p[k].mean() * 100), 2) for k in STRAT_KEYS if k in df_p.columns},
    }
    with open(DATA_DIR / "m4a_qwen_corpus_stats.json", "w", encoding="utf-8") as fh:
        json.dump(out_meta, fh, ensure_ascii=False, indent=2)
    print("Stage 5b (Qwen 3.7 Flash) COMPLETE:", json.dumps(out_meta, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
