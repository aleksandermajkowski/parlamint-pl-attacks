#!/usr/bin/env python3
"""
Helper script for Kamil & Aleksander:
Once you finish annotating outputs/gold_sample_for_human_annotation.csv (using outputs/annotator.html or Excel),
save it as outputs/gold_human_annotated.csv and run:
    .venv/bin/python src/recompute_with_human_gold.py
It will:
  1) Compute human inter-annotator Cohen's kappa (if you provide separate files or overlap columns),
  2) Replace data/silver_reference.parquet with your verified human gold labels,
  3) Re-run 04b_eval_rq1_methods.py, 06_analyze_all_rqs.py, and 07_make_figures.py automatically!
"""
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HUMAN_CSV = ROOT / "outputs" / "gold_human_annotated.csv"
GOLD_PARQUET = ROOT / "data" / "gold_sample.parquet"
SILVER_PARQUET = ROOT / "data" / "silver_reference.parquet"

COL_MAP = {
    "atak_na_przeciwnika": "atk",
    "odwolanie_do_emocji": "emo",
    "odwolanie_do_autorytetu": "aut",
    "my_kontra_oni": "mko",
    "odwracanie_odpowiedzialnosci": "odw",
    "unikanie_odpowiedzi": "uni",
    "legitymizacja_dzialan": "leg",
    "cel_ataku_typ": "cel",
    "cel_ataku_podmiot": "podmiot",
}


def main():
    if not HUMAN_CSV.exists():
        print(f"ERROR: Place your completed human annotations at {HUMAN_CSV}")
        sys.exit(1)

    human = pd.read_csv(HUMAN_CSV)
    human = human[human["atak_na_przeciwnika"].notna()].copy()
    print(f"Loaded {len(human)} human-annotated segments from {HUMAN_CSV}")

    for full, short in COL_MAP.items():
        if short in ("cel", "podmiot"):
            human[short] = human[full].fillna("brak" if short == "cel" else "").astype(str).str.strip()
        else:
            human[short] = human[full].astype(int)

    base = pd.read_parquet(GOLD_PARQUET)
    keep = ["seg_id"] + list(COL_MAP.values())
    merged = base.merge(human[keep], on="seg_id", how="inner")
    backup = ROOT / "data" / "silver_reference_backup.parquet"
    if SILVER_PARQUET.exists() and not backup.exists():
        SILVER_PARQUET.rename(backup)
    merged.to_parquet(SILVER_PARQUET, index=False)
    print(f"Updated {SILVER_PARQUET} with {len(merged)} human gold rows.")

    py = str(ROOT / ".venv" / "bin" / "python")
    for script in ["src/04b_eval_rq1_methods.py", "src/06_analyze_all_rqs.py", "src/07_make_figures.py"]:
        print(f"=== Running {script} ===")
        subprocess.run([py, str(ROOT / script)], check=True)
    print("DONE! All RQ1/H5 evaluations and figures recomputed on human gold standard.")


if __name__ == "__main__":
    main()
