#!/usr/bin/env python3
"""
Extract short, clear, representative real ParlaMint-PL 5.0 quotes for qualitative illustration in slides:
  - Economy attack (KO -> Rząd/PiS and PiS -> KO/Poprzednie rządy)
  - Foreign Policy attack (targeting UE/Zagranica vs domestic)
  - Homelessness case study examples (attack vs compassionate/authority appeal)
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def pick_best(sub: pd.DataFrame, max_chars: int = 165, min_chars: int = 75):
    c = sub[
        (sub["text"].str.len() >= min_chars)
        & (sub["text"].str.len() <= max_chars)
        & (sub["text"].str.match(r"^[A-ZĄĆĘŁŃÓŚŹŻ]"))
        & (sub["text"].str.contains(r"[.?!]$"))
    ]
    if len(c) == 0:
        c = sub[(sub["text"].str.len() >= min_chars) & (sub["text"].str.len() <= 210) & (sub["text"].str.contains(r"[.?!]$"))]
    if len(c) == 0:
        c = sub.sort_values(by="n_words")
    if len(c) == 0:
        return None
    row = c.iloc[0]
    return {
        "seg_id": row["seg_id"],
        "date": str(row["date"]),
        "body": str(row["body"]),
        "party": str(row["party_major"]),
        "speaker": str(row["speaker_name"]),
        "topic": str(row["topic_group"]),
        "cel": str(row["cel_refined"]),
        "podmiot": str(row["podmiot"]),
        "text": str(row["text"]),
    }


def main():
    df = pd.read_parquet(DATA_DIR / "corpus_annotated_m4.parquet")
    out = {}

    out["econ_ko_vs_gov"] = pick_best(
        df[(df["topic_group"] == "gospodarka") & (df["party_major"] == "KO") & (df["atk"] == 1) & (df["cel_refined"].isin(["rzad_obecny", "partia_pis"])) & (df["mko"] == 1)]
    )
    out["econ_pis_vs_prev"] = pick_best(
        df[(df["topic_group"] == "gospodarka") & (df["party_major"] == "PiS") & (df["atk"] == 1) & (df["cel_refined"].isin(["poprzednie_rzady", "partia_ko"]))]
    )
    out["fp_vs_ue"] = pick_best(
        df[(df["topic_group"] == "polityka_zagraniczna") & (df["party_raw"] == "PiS") & (df["atk"] == 1) & (df["cel_refined"] == "ue_zagranica") & (df["podmiot"].str.contains("Komisja|Unia", case=False, na=False))]
    )
    out["fp_non_attack_leg"] = pick_best(
        df[(df["topic_group"] == "polityka_zagraniczna") & (df["atk"] == 0) & (df["aut"] == 1) & (df["leg"] == 1)]
    )
    out["homeless_atk"] = pick_best(
        df[(df["in_homeless_case_study"]) & (df["atk"] == 1)]
    )
    out["homeless_emo_aut"] = pick_best(
        df[(df["in_homeless_case_study"]) & (df["atk"] == 0) & (df["emo"] == 1)]
    )

    (DATA_DIR / "qualitative_examples.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
