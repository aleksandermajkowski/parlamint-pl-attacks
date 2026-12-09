#!/usr/bin/env python3
"""
Step 3b: Build an upgraded, publication-grade Gold Standard (N=600) via a
3-lab Flagship Frontier Committee + Claude Opus 5.5 Borderline Adjudicator:
  - Annotator A: anthropic/claude-sonnet-5.5 (reasoning=low)
  - Annotator B: openai/gpt-4.1
  - Annotator C: google/gemini-3.8-flash (reasoning=minimal)
  - Senior Adjudicator: anthropic/claude-opus-5.5 on ALL 2-vs-1 splits on `atk` or `cel` disagreements
    (produces adjudicated verdict + 1-sentence Polish `uzasadnienie`).

Computes Fleiss' kappa, Krippendorff's alpha (nominal), and all 3 pairwise Cohen's kappas.
Outputs:
  - outputs/gold_standard_600.csv (full reusable annotated gold standard)
  - data/gold_standard.parquet & updates data/silver_reference.parquet (for downstream RQ1/M1-M3/H5)
  - data/gold_standard_meta.json
"""
import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from openrouter_utils import (
    STRAT_FULL,
    STRAT_KEYS,
    VALID_TARGETS,
    classify_rows_async,
    get_api_key,
    normalize_item,
    parse_json_response,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
GOLD_DIR = DATA_DIR / "gold_frontier_preds"
GOLD_DIR.mkdir(exist_ok=True)


def load_jsonl_df(path: Path) -> pd.DataFrame:
    recs = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                recs.append(json.loads(line))
    return pd.DataFrame(recs).drop_duplicates(subset=["seg_id"], keep="last")


def fleiss_kappa_binary(mat: np.ndarray) -> float:
    """mat shape (N, R) with 0/1 ratings from R raters."""
    N, R = mat.shape
    n1 = mat.sum(axis=1)
    n0 = R - n1
    p1 = n1.sum() / (N * R)
    p0 = 1.0 - p1
    P_i = (n1 * (n1 - 1) + n0 * (n0 - 1)) / (R * (R - 1))
    P_bar = P_i.mean()
    P_e = p1**2 + p0**2
    if abs(1.0 - P_e) < 1e-12:
        return 1.0
    return float((P_bar - P_e) / (1.0 - P_e))


def krippendorff_alpha_binary(mat: np.ndarray) -> float:
    """Exact Krippendorff's alpha for complete nominal binary matrix (N, R)."""
    N, R = mat.shape
    # Observed disagreement Do
    n1 = mat.sum(axis=1)
    n0 = R - n1
    Do = float(np.sum(2 * n1 * n0 / (R - 1)) / (N * R))
    # Expected disagreement De
    tot1 = float(n1.sum())
    tot0 = float(n0.sum())
    tot = N * R
    De = float(2 * tot1 * tot0 / (tot * (tot - 1)))
    if De < 1e-12:
        return 1.0
    return float(1.0 - Do / De)


ADJUDICATOR_SYSTEM = """Jesteś głównym arbitrem (senior politolog) tworzącym Złoty Standard anotacji debat parlamentarnych Sejmu i Senatu RP (ParlaMint-PL 5.0).
Otrzymujesz akapit wypowiedzi polityka oraz niezależne głosy 3 ekspertów (A, B, C), którzy się nie zgodzili co do obecności ataku (`atk`) lub jego celu (`cel`).

Zasady arbitrażu:
- `atk = 1` WYŁĄCZNIE gdy mówca przypisuje winę, podważa kompetencje/intencje, kłamstwo, nieudolność lub szkodliwe działanie konkretnej partii, polityka, rządu, poprzedników lub UE (w tym wyraźna ironia/pytanie retoryczne z oskarżeniem).
- `atk = 0` dla czysto merytorycznych uwag legislacyjnych, neutralnych opisów stanu rzeczy, technicznych pytań lub apeli bez wskazywania winnego aktora politycznego.
- Rozstrzygnij również pozostałe 6 strategii (emo, aut, mko, odw, uni, leg) oraz dokładny `cel` (z listy: brak | rzad_obecny | partia_pis | partia_ko | partia_lewica | partia_psl | partia_konfederacja | partia_kukiz15 | poprzednie_rzady | opozycja_ogolnie | ue_zagranica | inne) i `podmiot` (nazwisko/instytucja jeśli jawnie wspomniane).
- Podaj krótkie, konkretne 1-zdaniowe `uzasadnienie` po polsku (max 160 znaków).

Zwróć WYŁĄCZNIE poprawny JSON:
{"atk":0,"emo":0,"aut":0,"mko":0,"odw":0,"uni":0,"leg":0,"cel":"brak","podmiot":"","temat":"gospodarka","uzasadnienie":"..."}"""


async def adjudicate_splits(split_items: List[Dict[str, Any]], ckpt_path: Path) -> Dict[str, Any]:
    done = set()
    if ckpt_path.exists():
        for line in open(ckpt_path, encoding="utf-8"):
            if line.strip():
                try:
                    done.add(json.loads(line)["seg_id"])
                except Exception:
                    pass
    todo = [x for x in split_items if x["seg_id"] not in done]
    print(f"[Opus 5.5 Adjudicator] Total splits={len(split_items)}, done={len(done)}, todo={len(todo)}")
    if not todo:
        return {"processed": 0, "cost_usd": 0.0, "elapsed_s": 0.0}

    sem = asyncio.Semaphore(12)
    lock = asyncio.Lock()
    stats = {"processed": 0, "failed": 0, "cost_usd": 0.0}
    t0 = time.time()
    headers = {"Authorization": f"Bearer {get_api_key()}", "Content-Type": "application/json"}

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=20)) as client:
        fh = open(ckpt_path, "a", encoding="utf-8")

        async def do_one(item: Dict[str, Any]):
            user_msg = (
                f"Mówca: {item['party_major']} ({item['status_resolved']}, {item['year']}), temat CAP: {item['topic_group']}\n"
                f"Tekst: {item['text'][:1300]}\n\n"
                f"Głosy 3 ekspertów:\n"
                f"- Ekspert A (Claude Sonnet 5.5): atk={item['va']['atk']}, cel={item['va']['cel']}, podmiot={item['va']['podmiot']}\n"
                f"- Ekspert B (GPT-4.1):           atk={item['vb']['atk']}, cel={item['vb']['cel']}, podmiot={item['vb']['podmiot']}\n"
                f"- Ekspert C (Gemini 3.8 Flash):  atk={item['vc']['atk']}, cel={item['vc']['cel']}, podmiot={item['vc']['podmiot']}\n"
                f"Rozstrzygnij i zwróć JSON."
            )
            payload = {
                "model": "anthropic/claude-opus-5.5",
                "messages": [
                    {"role": "system", "content": ADJUDICATOR_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.0,
                "max_tokens": 550,
                "reasoning": {"effort": "low"},
            }
            async with sem:
                for attempt in range(4):
                    try:
                        r = await client.post("https://openrouter.ai/api/v1/chat/completions", json=payload, timeout=60.0)
                        if r.status_code == 200:
                            j = r.json()
                            u = j.get("usage") or {}
                            c = float(u.get("cost") or 0.0)
                            stats["cost_usd"] += c
                            txt = (j["choices"][0]["message"].get("content") or "").strip()
                            parsed = parse_json_response(txt)
                            if parsed and "atk" in parsed:
                                norm = normalize_item(parsed)
                                norm["uzasadnienie"] = str(parsed.get("uzasadnienie", ""))[:200]
                                rec = {"seg_id": item["seg_id"], **norm}
                                async with lock:
                                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                    fh.flush()
                                    stats["processed"] += 1
                                    if stats["processed"] % 25 == 0 or stats["processed"] == len(todo):
                                        print(f"  [Opus 5.5] {stats['processed']}/{len(todo)} | cost=${stats['cost_usd']:.3f} | {time.time()-t0:.1f}s", flush=True)
                                return
                        await asyncio.sleep(1.5 * (attempt + 1))
                    except Exception:
                        await asyncio.sleep(1.5 * (attempt + 1))
                stats["failed"] += 1

        try:
            await asyncio.gather(*(do_one(it) for it in todo))
        finally:
            fh.close()
    stats["elapsed_s"] = round(time.time() - t0, 2)
    return stats


async def main():
    gold = pd.read_parquet(DATA_DIR / "gold_sample.parquet")
    rows = gold[["seg_id", "party_major", "status_resolved", "year", "text"]].to_dict(orient="records")
    print(f"Building Flagship 3-Lab + Opus 5.5 Gold Standard on N={len(rows)} segments...")

    pa = GOLD_DIR / "gold_claude_sonnet_5_5.jsonl"
    pb = GOLD_DIR / "gold_gpt_4_1.jsonl"
    pc = GOLD_DIR / "gold_gemini_3_8_flash.jsonl"

    st_a, st_b, st_c = await asyncio.gather(
        classify_rows_async(rows, "anthropic/claude-sonnet-5.5", pa, batch_size=5, concurrency=15, max_tokens_per_item=190),
        classify_rows_async(rows, "openai/gpt-4.1", pb, batch_size=5, concurrency=15, max_tokens_per_item=140),
        classify_rows_async(rows, "google/gemini-3.8-flash", pc, batch_size=5, concurrency=15, max_tokens_per_item=160),
    )

    da = load_jsonl_df(pa).set_index("seg_id")
    db = load_jsonl_df(pb).set_index("seg_id")
    dc = load_jsonl_df(pc).set_index("seg_id")

    common = [sid for sid in gold["seg_id"] if sid in da.index and sid in db.index and sid in dc.index]
    print(f"Complete 3-flagship coverage: {len(common)} / {len(gold)}")

    # Compute Fleiss' kappa, Krippendorff's alpha, and pairwise Cohen's kappa across the 3 flagship labs
    reliability = {}
    for k in STRAT_KEYS:
        ya = da.loc[common, k].astype(int).values
        yb = db.loc[common, k].astype(int).values
        yc = dc.loc[common, k].astype(int).values
        mat = np.column_stack([ya, yb, yc])
        unanimous = float(((mat.sum(axis=1) == 0) | (mat.sum(axis=1) == 3)).mean() * 100)
        reliability[k] = {
            "fleiss_kappa": round(fleiss_kappa_binary(mat), 4),
            "krippendorff_alpha": round(krippendorff_alpha_binary(mat), 4),
            "unanimous_3of3_pct": round(unanimous, 2),
            "kappa_sonnet_vs_gpt41": round(float(cohen_kappa_score(ya, yb)), 4),
            "kappa_sonnet_vs_gemini38": round(float(cohen_kappa_score(ya, yc)), 4),
            "kappa_gpt41_vs_gemini38": round(float(cohen_kappa_score(yb, yc)), 4),
            "rates_pct": {
                "claude_sonnet_5_5": round(float(ya.mean() * 100), 1),
                "gpt_4_1": round(float(yb.mean() * 100), 1),
                "gemini_3_8_flash": round(float(yc.mean() * 100), 1),
            },
        }
    print("3-Flagship Reliability (Fleiss kappa / Krippendorff alpha):")
    print(json.dumps({k: {"fleiss_k": v["fleiss_kappa"], "alpha": v["krippendorff_alpha"], "unanimous%": v["unanimous_3of3_pct"], "rates": v["rates_pct"]} for k, v in reliability.items()}, indent=2))

    # Identify all borderline splits on `atk` (where sum in {1, 2}) OR target splits when unanimous atk=1
    gold_idx = gold.set_index("seg_id")
    split_items = []
    for sid in common:
        ra, rb, rc = da.loc[sid], db.loc[sid], dc.loc[sid]
        atk_sum = int(ra["atk"]) + int(rb["atk"]) + int(rc["atk"])
        cels = {ra["cel"], rb["cel"], rc["cel"]}
        is_atk_split = atk_sum in (1, 2)
        is_cel_split = (atk_sum == 3) and (len(cels) == 3)
        if is_atk_split or is_cel_split:
            g = gold_idx.loc[sid]
            split_items.append(
                {
                    "seg_id": sid,
                    "party_major": g["party_major"],
                    "status_resolved": g["status_resolved"],
                    "year": int(g["year"]),
                    "topic_group": g["topic_group"],
                    "text": g["text"],
                    "va": ra.to_dict(),
                    "vb": rb.to_dict(),
                    "vc": rc.to_dict(),
                }
            )

    adj_path = GOLD_DIR / "gold_opus_5_5_adjudicator.jsonl"
    st_adj = await adjudicate_splits(split_items, adj_path)
    d_adj = load_jsonl_df(adj_path).set_index("seg_id") if adj_path.exists() and adj_path.stat().st_size > 0 else pd.DataFrame()

    # Assemble final Gold Standard
    final_rows = []
    for sid in common:
        ra, rb, rc = da.loc[sid], db.loc[sid], dc.loc[sid]
        has_adj = sid in d_adj.index
        radj = d_adj.loc[sid] if has_adj else None

        atk_sum = int(ra["atk"]) + int(rb["atk"]) + int(rc["atk"])
        rec = {
            "seg_id": sid,
            "consensus_type": "3/3_jednoglosny" if (atk_sum in (0, 3) and not has_adj) else "arbitraz_opus_5_5",
            "vote_atk_sum": atk_sum,
        }
        if has_adj:
            for k in STRAT_KEYS:
                # For atk use Opus adjudicator directly; for secondary strategies majority of 3 + Opus tiebreak
                if k == "atk":
                    rec[k] = int(radj[k])
                else:
                    s3 = int(ra[k]) + int(rb[k]) + int(rc[k])
                    rec[k] = 1 if (s3 >= 2 or (s3 == 1 and int(radj[k]) == 1)) else 0
            rec["cel"] = radj["cel"] if rec["atk"] == 1 else "brak"
            rec["podmiot"] = radj["podmiot"] if rec["atk"] == 1 else ""
            rec["temat_gold"] = radj["temat"]
            rec["uzasadnienie"] = radj.get("uzasadnienie", "")
        else:
            for k in STRAT_KEYS:
                s3 = int(ra[k]) + int(rb[k]) + int(rc[k])
                rec[k] = 1 if s3 >= 2 else 0
            if rec["atk"] == 0:
                rec["cel"] = "brak"
                rec["podmiot"] = ""
            else:
                cels = [c for c in [ra["cel"], rb["cel"], rc["cel"]] if c != "brak"]
                rec["cel"] = pd.Series(cels).mode().iloc[0] if cels else "inne"
                pods = [p for p in [ra["podmiot"], rb["podmiot"], rc["podmiot"]] if p]
                rec["podmiot"] = pods[0] if pods else ""
            rec["temat_gold"] = pd.Series([ra["temat"], rb["temat"], rc["temat"]]).mode().iloc[0]
            rec["uzasadnienie"] = "Konsensus 3/3 niezależnych modeli flagowych (Claude Sonnet 5.5, GPT-4.1, Gemini 3.8 Flash)."
        final_rows.append(rec)

    gold_final = gold.merge(pd.DataFrame(final_rows), on="seg_id", how="inner")
    gold_final.to_parquet(DATA_DIR / "gold_standard.parquet", index=False)
    # Also replace silver_reference.parquet so downstream 04b_eval_rq1_methods.py automatically uses upgraded Gold Standard!
    gold_final.to_parquet(DATA_DIR / "silver_reference.parquet", index=False)

    # Export clean reusable CSV: outputs/gold_standard_600.csv
    exp = gold_final[
        [
            "gold_idx", "seg_id", "date", "body", "party_major", "status_resolved",
            "speaker_name", "topic_group", "topic_en", "temat_gold", "in_homeless_case_study",
            "text", *STRAT_KEYS, "cel", "podmiot", "consensus_type", "vote_atk_sum", "uzasadnienie",
        ]
    ].rename(columns={**STRAT_FULL, "cel": "cel_ataku_typ", "podmiot": "cel_ataku_podmiot"})
    exp.to_csv(OUT_DIR / "gold_standard_600.csv", index=False, encoding="utf-8-sig")

    tot_gold_cost = st_a["cost_usd"] + st_b["cost_usd"] + st_c["cost_usd"] + st_adj["cost_usd"]
    meta = {
        "n_gold": int(len(gold_final)),
        "n_unanimous_atk": int((gold_final["vote_atk_sum"].isin([0, 3])).sum()),
        "pct_unanimous_atk": round(float(gold_final["vote_atk_sum"].isin([0, 3]).mean() * 100), 2),
        "n_opus_adjudicated": int(len(split_items)),
        "gold_positive_rates_pct": {k: round(float(gold_final[k].mean() * 100), 2) for k in STRAT_KEYS},
        "reliability_3flagships": reliability,
        "costs": {
            "claude_sonnet_5_5": st_a,
            "gpt_4_1": st_b,
            "gemini_3_8_flash": st_c,
            "claude_opus_5_5_adjudicator": st_adj,
            "total_gold_upgrade_usd": round(tot_gold_cost, 4),
        },
    }
    with open(DATA_DIR / "gold_standard_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f"\nGOLD STANDARD COMPLETE! N={len(gold_final)}, atk_rate={gold_final['atk'].mean()*100:.1f}%, "
          f"unanimous_atk={meta['pct_unanimous_atk']}%, Fleiss_k(atk)={reliability['atk']['fleiss_kappa']}, "
          f"Krippendorff_a(atk)={reliability['atk']['krippendorff_alpha']}, cost=${tot_gold_cost:.4f}")


if __name__ == "__main__":
    asyncio.run(main())
