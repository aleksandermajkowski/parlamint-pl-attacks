#!/usr/bin/env python3
"""
Step 5c: Expand M4 annotation from the 30,056 stratified sample to a
100% FULL CENSUS of ALL 114,594 major-party target-topic segments (>=15 words)
plus ALL 445 strict homelessness segments across ParlaMint-PL 5.0 (2015-2022) —
ZERO sampling error!
Reuses all 30,056 already-annotated segments from data/m4_working_m4_deepseek_v4_1_flash.jsonl.
"""
import asyncio
import json
from pathlib import Path

import pandas as pd

from openrouter_utils import STRAT_KEYS, classify_rows_async

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

MAJOR_PARTIES = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]
TARGET_TOPICS = [
    "gospodarka",
    "polityka_zagraniczna",
    "obronnosc",
    "mieszkalnictwo",
    "migracje",
    "zdrowie",
]


async def main():
    df = pd.read_parquet(DATA_DIR / "segments_all.parquet")
    df["year"] = df["date"].astype(str).str[:4].astype(int)

    main_census = df[
        (df["party_major"].isin(MAJOR_PARTIES))
        & (df["topic_group"].isin(TARGET_TOPICS))
        & (df["n_words"] >= 15)
    ].copy()
    main_census["pop_N_cell"] = main_census.groupby(["party_major", "topic_group"])["seg_id"].transform("count")
    main_census["sample_n_cell"] = main_census["pop_N_cell"]
    main_census["pop_weight"] = 1.0  # 100% FULL CENSUS -> exact weight 1.0!
    main_census["sample_source"] = "stratified_main"

    hom_all = df[(df["is_homeless_strict"]) & (df["n_words"] >= 15)].copy()
    existing_ids = set(main_census["seg_id"])
    hom_extra = hom_all[~hom_all["seg_id"].isin(existing_ids)].copy()
    hom_extra["pop_N_cell"] = len(hom_all)
    hom_extra["sample_n_cell"] = len(hom_all)
    hom_extra["pop_weight"] = 1.0
    hom_extra["sample_source"] = "homeless_census_extra"

    census = pd.concat([main_census, hom_extra], ignore_index=True)
    census["in_homeless_case_study"] = census["is_homeless_strict"]
    census.to_parquet(DATA_DIR / "corpus_full_census.parquet", index=False)
    print(f"Built 100% FULL CENSUS table: {len(census):,} segments (main={len(main_census):,}, extra_homeless={len(hom_extra):,})")

    rows = census[["seg_id", "party_major", "status_resolved", "year", "text"]].to_dict(orient="records")
    ckpt = DATA_DIR / "m4_working_m4_deepseek_v4_1_flash.jsonl"

    stats = await classify_rows_async(
        rows,
        model="deepseek/deepseek-v4.1-flash-1017",
        checkpoint_path=ckpt,
        batch_size=8,
        concurrency=50,
        max_tokens_per_item=125,
    )

    recs = []
    with open(ckpt, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    df_p = pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")
    df_p.to_parquet(DATA_DIR / "preds_m4_census.parquet", index=False)

    cov = int(df_p["seg_id"].isin(set(census["seg_id"])).sum())
    meta = {
        **stats,
        "slug": "m4_deepseek_v4_1_flash",
        "coverage_n": cov,
        "total_census_n": int(len(census)),
        "coverage_pct": round(100.0 * cov / len(census), 2),
        "positive_rates_pct": {k: round(float(df_p[k].mean() * 100), 2) for k in STRAT_KEYS if k in df_p.columns},
    }
    with open(DATA_DIR / "m4_census_stats.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print("100% FULL CENSUS COMPLETE:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
