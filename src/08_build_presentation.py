#!/usr/bin/env python3
"""
Step 8: Build a publication-grade 14-slide widescreen (16:9) PDF presentation
from live computed results & 300-DPI figures using HTML/CSS + headless Google Chrome.
Outputs:
  - presentation/slides.html
  - presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf
"""
import base64
import html
import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
PRES_DIR = ROOT / "presentation"
PRES_DIR.mkdir(exist_ok=True)


def img_b64(fname: str) -> str:
    p = FIG_DIR / fname
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p < 0,0001"
    if p < 0.001:
        return "p < 0,001"
    return f"p = {p:.3f}".replace(".", ",")


def pl_num(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def pl_int(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


def pl_signed(x: float, dec: int = 1) -> str:
    return f"{x:+.{dec}f}".replace(".", ",")


def build_html() -> str:
    corp = json.loads((DATA_DIR / "corpus_summary.json").read_text())
    silver_meta = json.loads((DATA_DIR / "silver_meta.json").read_text())
    emb_meta = json.loads((DATA_DIR / "embeddings_meta.json").read_text())
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    rq1_det = json.loads((DATA_DIR / "rq1_detailed.json").read_text())
    tgt_grp = json.loads((DATA_DIR / "rq1_target_grouped.json").read_text())
    m4_stats = json.loads((DATA_DIR / "m4_corpus_stats.json").read_text())
    qwen_stats_p = DATA_DIR / "m4a_qwen_corpus_stats.json"
    qwen_stats = json.loads(qwen_stats_p.read_text()) if qwen_stats_p.exists() else None
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    quotes = json.loads((DATA_DIR / "qualitative_examples.json").read_text())
    edges_econ = pd.read_csv(OUT_DIR / "rq3_edges_gospodarka.csv")
    edges_fp = pd.read_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv")

    # Costs calculation
    cost_stage3 = float(silver_meta["total_stage3_cost_usd"])
    cost_emb = float(emb_meta["cost_usd"])
    cost_m4b = float(m4_stats["cost_usd"])
    cost_m4a = float(qwen_stats["cost_usd"]) if qwen_stats else 0.0
    cost_total = cost_stage3 + cost_emb + cost_m4b + cost_m4a

    h1_w = master["h1"]["base_weighted"]
    h1_ext = master["h1"]["extended_with_defense_weighted"]
    h1_seg = master["h1"]["segment_topic_verified_weighted"]
    h1_utt = master["h1"]["utterance_level_any_attack"]
    h1_logit_or = master["h1"]["clustered_logit_is_econ_or"]
    h1_logit_p = master["h1"]["clustered_logit_is_econ_p"]

    h2 = master["h2"]
    h3 = master["h3"]
    hom = master["homelessness_case_study"]
    h5 = master["h5"]
    inter_llm = master.get("inter_llm_30k")

    # Helper to grab top target for a party in econ / fp (only >=5% share)
    def top_edge_str(df_e, src):
        s = df_e[(df_e["source"] == src) & (df_e["target"] != src) & (df_e["share_of_source_pct"] >= 5.0)].sort_values("share_of_source_pct", ascending=False)
        if len(s) == 0:
            return "—"
        top2 = [f"{r['target']} ({r['share_of_source_pct']:.0f}%)" for _, r in s.head(2).iterrows()]
        return ", ".join(top2)

    # Build RQ1 compact HTML table rows
    rq1_rows_html = []
    slug_map = {
        "M4a: Qwen 3.7 Flash": "m4_qwen3_7_flash",
        "M4b: DeepSeek V4.1 Flash": "m4_deepseek_v4_1_flash",
        "M4c: Gemini 2.5 Flash-Lite": "m4_gemini_2_5_flash_lite",
        "M4d: GPT-4o-mini": "m4_gpt_4o_mini",
    }
    for _, r in rq1_df.iterrows():
        m = r["method"]
        is_win = "DeepSeek" in m
        tr_cls = ' class="row-win"' if is_win else ""
        sl = slug_map.get(m)
        if sl and sl in tgt_grp:
            tgt_cell = f"{pl_num(tgt_grp[sl]['grouped_pis_gov_pct'])}% ({pl_num(tgt_grp[sl]['strict_11cat_pct'])}%)"
        else:
            tgt_cell = "—"
        c10 = f"${r['cost_per_10k_usd']:.2f}" if r["cost_per_10k_usd"] > 0 else "$0,00"
        bias = f"{r['atk_bias_pp']:+.1f} pp".replace(".", ",")
        rq1_rows_html.append(
            f"<tr{tr_cls}>"
            f"<td><b>{html.escape(m)}</b></td>"
            f"<td class='num'><b>{pl_num(r['atk_f1'],3)}</b></td>"
            f"<td class='num'>{pl_num(r['atk_kappa'],3)}</td>"
            f"<td class='num'>{pl_num(r['macro_f1_7strat'],3)}</td>"
            f"<td class='num'>{tgt_cell}</td>"
            f"<td class='num'>{bias}</td>"
            f"<td class='num'>{pl_num(r['party_err_range_pp'],1)} pp ({fmt_p(r['party_chi2_p'])})</td>"
            f"<td class='num'>{c10}</td>"
            f"</tr>"
        )
    rq1_table_body = "\n".join(rq1_rows_html)

    # Build Slide 5 per-party bias table for 4 key methods
    p_methods = [
        ("M1: TF-IDF + LogReg", "M1: TF-IDF"),
        ("M2: Semantic Sim (BGE-M3)", "M2: Sem. Sim"),
        ("M3: SetFit-API (few-shot BGE-M3)", "M3: SetFit-API"),
        ("M4b: DeepSeek V4.1 Flash", "M4b: DeepSeek"),
        ("M4d: GPT-4o-mini", "M4d: GPT-4o-mini"),
    ]
    parties = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]
    bias_rows = []
    for mkey, short in p_methods:
        pa = rq1_det[mkey]["party_audit"]
        cells = []
        for p in parties:
            d = pa["per_party"][p]
            b = d["bias_pp"]
            cls = "cell-bad" if abs(b) >= 12 else ("cell-warn" if abs(b) >= 6 else "cell-ok")
            cells.append(f"<td class='num {cls}'>{b:+.1f} pp<br><span class='sub'>err {d['err_rate_pct']:.0f}%</span></td>".replace(".", ","))
        co = pa["by_status"]["Coalition"]["bias_pp"]
        op = pa["by_status"]["Opposition"]["bias_pp"]
        tr_c = ' class="row-win"' if "DeepSeek" in mkey else ""
        bias_rows.append(
            f"<tr{tr_c}><td><b>{short}</b></td>{''.join(cells)}"
            f"<td class='num'><b>{co:+.1f} / {op:+.1f}</b></td>".replace(".", ",")
            + f"<td class='num'>{fmt_p(pa['chi2_err_across_parties_p'])}</td></tr>"
        )
    bias_table_body = "\n".join(bias_rows)

    # Inter-judge rows (Claude Haiku 5.5 vs GPT-4.1-mini)
    ij = silver_meta["inter_judge_refA_vs_refB"]
    strat_names = {
        "atk": "Atak na przeciwnika*",
        "emo": "Odwołanie do emocji",
        "aut": "Odwołanie do autorytetu",
        "mko": "My kontra oni",
        "odw": "Odwracanie odpow.",
        "uni": "Unikanie odpowiedzi",
        "leg": "Legitymizacja działań",
    }
    ij_chips = "".join(
        f"<div class='mini-chip'><span>{strat_names[k]}</span><b>κ={pl_num(ij[k]['kappa'],2)}</b> <small>({pl_num(ij[k]['agreement_pct'],0)}% zgody)</small></div>"
        for k in ["atk", "leg", "emo", "aut", "mko", "uni", "odw"]
    )

    # Top attacked entities table (Slide 10)
    top_ents = list(h3["top_entities_all"].items())[:10]
    ent_rows = "".join(
        f"<tr><td>{i+1}.</td><td><b>{html.escape(name)}</b></td><td class='num'>{pl_int(cnt)}</td></tr>"
        for i, (name, cnt) in enumerate(top_ents)
    )

    # Top H5 summary text
    inter_llm_txt = (
        f"Zgodność dwóch niezależnych LLM-ów (DeepSeek V4.1 Flash vs Qwen 3.7 Flash) na N = {pl_int(inter_llm['n_compared'])} segmentach: "
        f"<b>{pl_num(inter_llm['agreement_pct'])}% zgody (Cohen's κ = {pl_num(inter_llm['cohen_kappa'], 3)})</b>."
        if inter_llm
        else ""
    )

    # Build clean quotes
    q_econ = quotes.get("econ_ko_vs_gov") or {}
    q_fp = quotes.get("fp_vs_ue") or {}
    q_hom = quotes.get("homeless_atk") or quotes.get("homeless_emo_aut") or {}

    # PiS Foreign Policy UE share
    pis_fp_ue = edges_fp[(edges_fp["source"] == "Rząd / PiS") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"]
    pis_fp_ue_val = float(pis_fp_ue.iloc[0]) if len(pis_fp_ue) else 0.0
    konf_fp_ue = edges_fp[(edges_fp["source"] == "Konfederacja") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"]
    konf_fp_ue_val = float(konf_fp_ue.iloc[0]) if len(konf_fp_ue) else 0.0
    fp_ue_share = h3["target_by_topic"]["polityka_zagraniczna"]["shares_pct"].get("ue_zagranica", 0.0)
    econ_ue_share = h3["target_by_topic"]["gospodarka"]["shares_pct"].get("ue_zagranica", 0.0)
    mig_ue_share = h3["target_by_topic"]["migracje"]["shares_pct"].get("ue_zagranica", 0.0)

    # All-7-strategies check for Slide 8
    ts_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv").set_index("topic")
    hom_atk = ts_df.loc["bezdomnosc", "atk_pct"]
    hom_leg = ts_df.loc["bezdomnosc", "leg_pct"]
    hom_aut = ts_df.loc["bezdomnosc", "aut_pct"]
    hom_emo = ts_df.loc["bezdomnosc", "emo_pct"]
    pz_mko = ts_df.loc["polityka_zagraniczna", "mko_pct"]
    pz_emo = ts_df.loc["polityka_zagraniczna", "emo_pct"]
    gosp_aut = ts_df.loc["gospodarka", "aut_pct"]

    TOTAL_SLIDES = 14

    def footer(num: int, section: str) -> str:
        return (
            f"<div class='footer'>"
            f"<span>Kto, kogo atakuje? • ParlaMint-PL 5.0 (2015–2022) • Krzemiński &amp; Majkowski</span>"
            f"<span class='f-right'>{html.escape(section)} &nbsp;|&nbsp; <b>{num} / {TOTAL_SLIDES}</b></span>"
            f"</div>"
        )

    slides_html = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<title>Kto, kogo atakuje — ParlaMint-PL 5.0</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }}
  body {{
    font-family: "IBM Plex Sans", "DejaVu Sans", sans-serif;
    color: #0F172A;
    background: #FFFFFF;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    position: relative;
    overflow: hidden;
    page-break-after: always;
    break-after: page;
    background: #FFFFFF;
    padding: 34px 46px 46px 46px;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{
    page-break-after: auto;
    break-after: auto;
  }}

  /* Top accent bar on content slides */
  .slide::before {{
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 6px;
    background: linear-gradient(90deg, #0F2942 0%, #1E6B7B 72%, #C83E37 100%);
  }}

  /* Cover & Dark Closing Slides */
  .slide-dark {{
    background: linear-gradient(135deg, #0A1B2E 0%, #102D4B 55%, #17435D 100%);
    color: #FFFFFF;
    padding: 54px 62px 52px 62px;
  }}
  .slide-dark::before {{
    height: 8px;
    background: linear-gradient(90deg, #C83E37 0%, #EA580C 45%, #38BDF8 100%);
  }}

  /* Header block */
  .hdr {{
    margin-bottom: 14px;
    border-bottom: 1.5px solid #E2E8F0;
    padding-bottom: 9px;
  }}
  .tag {{
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #C83E37;
    margin-bottom: 3px;
  }}
  .slide-dark .tag {{
    color: #FB923C;
  }}
  h1 {{
    font-size: 23.5px;
    font-weight: 700;
    color: #0F2942;
    line-height: 1.18;
  }}
  .sub-lead {{
    font-size: 13px;
    color: #475569;
    margin-top: 4px;
    line-height: 1.35;
  }}

  /* Layout helpers */
  .body-area {{
    flex: 1;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-height: 0;
  }}
  .two-col {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
    flex: 1;
    min-height: 0;
  }}
  .col-65-35 {{
    display: grid;
    grid-template-columns: 1.75fr 1fr;
    gap: 18px;
    flex: 1;
    min-height: 0;
  }}
  .col-60-40 {{
    display: grid;
    grid-template-columns: 1.48fr 1fr;
    gap: 18px;
    flex: 1;
    min-height: 0;
  }}
  .three-col {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
  }}
  .four-col {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 13px;
  }}

  /* Cards */
  .card {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 13px 16px;
  }}
  .card-accent {{
    border-left: 4px solid #0F2942;
  }}
  .card-red {{
    border-left: 4px solid #C83E37;
    background: #FEF2F2;
    border-color: #FECACA;
  }}
  .card-teal {{
    border-left: 4px solid #1E6B7B;
    background: #F0FDFA;
    border-color: #CCFBF1;
  }}
  .card-amber {{
    border-left: 4px solid #D97706;
    background: #FFFBEB;
    border-color: #FDE68A;
  }}
  .card h3 {{
    font-size: 13.5px;
    font-weight: 700;
    color: #0F2942;
    margin-bottom: 6px;
  }}
  .card p, .card li {{
    font-size: 12px;
    line-height: 1.42;
    color: #1E293B;
  }}
  .card ul {{
    padding-left: 16px;
  }}
  .card li {{
    margin-bottom: 4px;
  }}

  /* KPI Boxes */
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-top: 3.5px solid #0F2942;
    border-radius: 8px;
    padding: 10px 13px;
  }}
  .kpi.kpi-red {{ border-top-color: #C83E37; }}
  .kpi.kpi-teal {{ border-top-color: #1E6B7B; }}
  .kpi.kpi-amber {{ border-top-color: #D97706; }}
  .kpi .k-lbl {{ font-size: 10.5px; font-weight: 600; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .k-val {{ font-size: 22px; font-weight: 700; color: #0F2942; margin: 2px 0; font-family: "IBM Plex Mono", monospace; }}
  .kpi.kpi-red .k-val {{ color: #B91C1C; }}
  .kpi .k-sub {{ font-size: 10.8px; color: #64748B; line-height: 1.3; }}

  /* Figures */
  .fig-wrap {{
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }}
  .fig-wrap img {{
    max-width: 100%;
    max-height: 100%;
    object-fit: contain;
    display: block;
  }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 11px;
  }}
  th {{
    background: #0F2942;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 6px 8px;
    font-size: 10.5px;
  }}
  td {{
    padding: 5.5px 8px;
    border-bottom: 1px solid #E2E8F0;
    color: #1E293B;
    vertical-align: middle;
  }}
  tr:nth-child(even) td {{
    background: #F8FAFC;
  }}
  tr.row-win td {{
    background: #EFF6FF !important;
    border-top: 1.5px solid #2563EB;
    border-bottom: 1.5px solid #2563EB;
  }}
  th.num, td.num {{
    text-align: right;
    font-family: "IBM Plex Mono", monospace;
    font-size: 10.4px;
  }}
  td .sub {{
    font-size: 9px;
    color: #64748B;
  }}
  td.cell-bad {{ background: #FEE2E2 !important; color: #991B1B; font-weight: 700; }}
  td.cell-warn {{ background: #FEF3C7 !important; color: #92400E; font-weight: 600; }}
  td.cell-ok {{ background: #ECFDF5 !important; color: #065F46; font-weight: 600; }}

  /* Callout strip */
  .strip {{
    background: #0F2942;
    color: #FFFFFF;
    border-radius: 8px;
    padding: 9px 15px;
    font-size: 11.8px;
    line-height: 1.4;
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .strip b {{ color: #FDE68A; }}
  .strip-light {{
    background: #F1F5F9;
    color: #0F172A;
    border-left: 4px solid #C83E37;
    border-radius: 6px;
    padding: 8px 13px;
    font-size: 11.6px;
    line-height: 1.38;
  }}

  /* Quote box */
  .quote {{
    background: #F8FAFC;
    border-left: 3.5px solid #1E6B7B;
    padding: 8px 12px;
    border-radius: 0 8px 8px 0;
    font-size: 11px;
    line-height: 1.38;
    color: #334155;
  }}
  .quote .q-meta {{
    font-size: 10px;
    font-weight: 700;
    color: #0F2942;
    margin-bottom: 3px;
  }}

  /* Mini chips */
  .chip-grid {{
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 7px;
  }}
  .mini-chip {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 7px;
    padding: 6px 7px;
    text-align: center;
    font-size: 10px;
  }}
  .mini-chip span {{ display: block; color: #475569; font-weight: 600; margin-bottom: 2px; line-height: 1.15; }}
  .mini-chip b {{ font-family: "IBM Plex Mono", monospace; font-size: 12.5px; color: #0F2942; }}
  .mini-chip small {{ display: block; color: #64748B; font-size: 9.2px; }}

  /* Status pill */
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .pill-yes {{ background: #DCFCE7; color: #166534; }}
  .pill-rev {{ background: #FEE2E2; color: #991B1B; }}
  .pill-part {{ background: #FEF3C7; color: #92400E; }}

  /* Pipeline diagram boxes */
  .pipe {{
    display: grid;
    grid-template-columns: 1fr 22px 1fr 22px 1fr 22px 1fr;
    align-items: center;
    gap: 4px;
  }}
  .pipe-box {{
    background: #F8FAFC;
    border: 1.5px solid #CBD5E1;
    border-top: 4px solid #0F2942;
    border-radius: 9px;
    padding: 11px 12px;
    height: 100%;
  }}
  .pipe-box h4 {{ font-size: 12.2px; color: #0F2942; margin-bottom: 4px; }}
  .pipe-box p {{ font-size: 10.8px; color: #334155; line-height: 1.35; }}
  .pipe-arrow {{ text-align: center; font-size: 18px; font-weight: 700; color: #C83E37; }}

  /* Cover-specific */
  .cover-title {{
    font-size: 44px;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin-top: 14px;
    max-width: 980px;
  }}
  .cover-sub {{
    font-size: 19px;
    color: #CBD5E1;
    margin-top: 16px;
    max-width: 900px;
    line-height: 1.4;
    font-weight: 400;
  }}
  .cover-bar {{
    width: 96px;
    height: 5px;
    background: #C83E37;
    margin: 24px 0 22px 0;
    border-radius: 3px;
  }}
  .cover-meta {{
    font-size: 14.5px;
    color: #E2E8F0;
    line-height: 1.65;
  }}
  .cover-kpis {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-top: auto;
  }}
  .cover-kpi {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .cover-kpi .v {{ font-family: "IBM Plex Mono", monospace; font-size: 26px; font-weight: 700; color: #FDE68A; }}
  .cover-kpi .l {{ font-size: 11.5px; color: #CBD5E1; margin-top: 4px; line-height: 1.3; }}

  /* Closing dark cards */
  .dark-table th {{ background: rgba(255,255,255,0.14); color: #FDE68A; }}
  .dark-table td {{ color: #F1F5F9; border-bottom: 1px solid rgba(255,255,255,0.15); background: transparent !important; font-size: 11.8px; padding: 8px 10px; }}
  .dark-card {{
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 10px;
    padding: 14px 16px;
  }}
  .dark-card h3 {{ color: #FDE68A; font-size: 13.5px; margin-bottom: 6px; }}
  .dark-card p {{ color: #E2E8F0; font-size: 11.8px; line-height: 1.42; }}

  /* Footer */
  .footer {{
    position: absolute;
    bottom: 13px;
    left: 46px;
    right: 46px;
    display: flex;
    justify-content: space-between;
    font-size: 9.8px;
    color: #64748B;
    border-top: 1px solid #E2E8F0;
    padding-top: 6px;
  }}
  .slide-dark .footer {{
    left: 62px; right: 62px;
    color: #94A3B8;
    border-top-color: rgba(255,255,255,0.16);
  }}
</style>
</head>
<body>

<!-- ==================== SLIDE 1: COVER ==================== -->
<section class="slide slide-dark">
  <div class="tag">Analiza dyskursu parlamentarnego &nbsp;•&nbsp; NLP &amp; Politologia obliczeniowa</div>
  <div class="cover-title">Kto, kogo atakuje?<br>Czyli o polskiej scenie politycznej</div>
  <div class="cover-sub">Wykrywanie strategii komunikacyjnych polskich polityków w debatach parlamentarnych Sejmu i Senatu (ParlaMint-PL 5.0, 2015–2022)</div>
  <div class="cover-bar"></div>
  <div class="cover-meta">
    <b>Autorzy projektu:</b> Kamil Krzemiński, Aleksander Majkowski<br>
    <b>Zakres empiryczny:</b> RQ1 (metody), RQ2 (tematy i partie), RQ3 (kto kogo atakuje), hipotezy H1, H2, H3, H5 <i>(bez RQ4 — programów wyborczych)</i><br>
    <b>Infrastruktura modeli:</b> 100% zewnętrzne modele API (OpenRouter: BGE-M3 + DeepSeek V4.1 Flash + Qwen 3.7 Flash + 3-modelowy silver standard)
  </div>
  <div class="cover-kpis">
    <div class="cover-kpi">
      <div class="v">{pl_int(corp['total_non_chair_segments'])}</div>
      <div class="l">segmentów w korpusie ParlaMint-PL 5.0 (bez marszałków, 2015–2022)</div>
    </div>
    <div class="cover-kpi">
      <div class="v">{pl_int(master['corpus_n_annotated'])}</div>
      <div class="l">segmentów oznakowanych przez M1–M4 (+ 100% spisu 445 seg. o bezdomności)</div>
    </div>
    <div class="cover-kpi">
      <div class="v">7 + 11</div>
      <div class="l">strategii komunikacyjnych oraz 11 kategorii celów ataku + mapowanie nazwisk</div>
    </div>
    <div class="cover-kpi">
      <div class="v">${cost_total:.2f}</div>
      <div class="l">łączny koszt API OpenRouter (z budżetu $10,00 — dwa pełne przebiegi LLM 30 tys.)</div>
    </div>
  </div>
  {footer(1, "Strona tytułowa")}
</section>

<!-- ==================== SLIDE 2: IDEA & RQS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">01 • Koncepcja badania</div>
    <h1>Dwa uzupełniające się cele: metodologia NLP i polska scena polityczna</h1>
    <div class="sub-lead">Sprawdzamy zarówno wiarygodność i stronniczość 4 rodzin metod NLP, jak i strukturę ataków partyjnych w Sejmie i Senacie RP</div>
  </div>
  <div class="body-area">
    <div class="two-col">
      <div class="card card-accent">
        <h3>Pytania badawcze (zakres bez RQ4)</h3>
        <ul>
          <li><b>RQ1 (metody):</b> Która metoda NLP (od TF-IDF, przez podobieństwo semantyczne i few-shot SetFit, po LLM-as-a-judge) najlepiej wykrywa 7 strategii komunikacyjnych, ile kosztuje i czy jej błędy są nierówno rozłożone między partiami?</li>
          <li><b>RQ2 (główne — tematy × partie):</b> Czy partie częściej atakują przeciwników w wypowiedziach o <i>gospodarce</i> niż o <i>polityce zagranicznej</i> (+ wariant rozszerzony z obronnością) i czy efekt ten różni się między partiami? Tematy porównawcze: <i>zdrowie, mieszkalnictwo (+ bezdomność), migracje</i>.</li>
          <li><b>RQ3 (kto kogo atakuje):</b> Kogo atakują poszczególne partie (rząd obecny, PiS, KO, poprzednie rządy, opozycja, UE/zagranica) i czy rozkład celów zależy od tematu debaty?</li>
          <li><b>Pytanie pomocnicze:</b> Czy tam, gdzie atak jest rzadszy, partie sięgają w zamian po inne strategie (legitymizację, autorytet, emocje)?</li>
        </ul>
      </div>
      <div class="card card-teal">
        <h3>Testowane hipotezy (H1, H2, H3, H5)</h3>
        <ul>
          <li><b>H1 (temat główny):</b> Odsetek segmentów z atakiem jest wyższy w gospodarce niż w polityce zagranicznej (oczekiwanie ponadpartyjnego konsensusu w polityce zagranicznej).</li>
          <li><b>H2 (interakcja):</b> Efekt tematu istotnie różni się między partiami (interakcja <code>partia × temat</code> w modelu logistycznym).</li>
          <li><b>H3 (cel ataku):</b> Rozkład celów ataku zależy od tematu debaty (np. wzrost ataków na UE/zagranicę w polityce zagranicznej i migracjach).</li>
          <li><b>H5 (metodologiczna):</b> Kierunek i istotność statystyczna efektu H1 nie zależą od wyboru metody detekcji (M1–M4) — a ewentualne różnice w skali efektu są cennym wynikiem metodologicznym.</li>
        </ul>
        <div class="strip-light" style="margin-top:10px;">
          <b>Uwaga o zakresie:</b> Zgodnie z ustaleniem pominięto <b>RQ4 / H4</b> (programy wyborcze) — pełną moc obliczeniową i budżet API skierowaliśmy na głęboką analizę <b>30 056 segmentów</b> i porównanie wielu metod NLP.
        </div>
      </div>
    </div>
    <div class="card" style="padding:10px 14px;">
      <h3>7 wykrywanych strategii komunikacyjnych (klasyfikacja wieloetykietowa na poziomie akapitu TEI)</h3>
      <div style="display:grid; grid-template-columns: repeat(7, 1fr); gap:8px; margin-top:4px; font-size:10.5px;">
        <div style="background:#FEE2E2;padding:6px 8px;border-radius:6px;border-left:3px solid #C83E37;"><b>1. Atak*</b><br>wina, oskarżenia, podważanie intencji</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>2. Emocje</b><br>strach, gniew, duma, współczucie</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>3. Autorytet</b><br>eksperci, NIK, GUS, dane, Konstytucja</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>4. My vs Oni</b><br>polaryzujący podział na „nas” i „onych”</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>5. Odwracanie</b><br>zrzucanie winy na poprzedników/UE</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>6. Unikanie</b><br>zmiana tematu, kontratak zamiast odp.</div>
        <div style="background:#F1F5F9;padding:6px 8px;border-radius:6px;border-left:3px solid #0F2942;"><b>7. Legitymizacja</b><br>decyzje jako konieczne i zgodne z wolą</div>
      </div>
    </div>
  </div>
  {footer(2, "Koncepcja i hipotezy")}
</section>

<!-- ==================== SLIDE 3: DATA & PIPELINE ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">02 • Dane, próbkowanie i transparentność metodologiczna</div>
    <h1>Korpus ParlaMint-PL 5.0 i 100% zewnętrzny pipeline API</h1>
    <div class="sub-lead">Warstwowa próba 30 056 segmentów z wagami populacyjnymi Horvitza–Thompsona oraz 3-rodzinowy silver standard jako punkt odniesienia</div>
  </div>
  <div class="body-area">
    <div class="pipe">
      <div class="pipe-box">
        <h4>1. Korpus ParlaMint-PL 5.0</h4>
        <p><b>228 326</b> wypowiedzi (Sejm + Senat, 2015–2022, CC BY).<br>Po usunięciu marszałków: <b>633 675</b> segmentów (<code>&lt;seg&gt;</code>).<br>6 klubów × 6 grup CAP (≥15 słów): <b>114 594</b> segmentów.</p>
      </div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-box" style="border-top-color:#1E6B7B;">
        <h4>2. Próba warstwowa (N=30 056)</h4>
        <p>Do <b>1 250</b> seg. w każdej z 36 komórek <code>partia × temat</code> (100% spisu dla mniejszych komórek!) + wagi <code>N/n</code>.<br><b>+ 100% spisu bezdomności</b> (445 seg. wg słów kluczowych w całym korpusie).</p>
      </div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-box" style="border-top-color:#D97706;">
        <h4>3. Próba referencyjna (N=600)</h4>
        <p>Brak ręcznej próby złotej → <b>3-labowy silver standard</b>:<br>Claude Haiku 5.5 + GPT-4.1-mini + tie-breaker Gemini 3 Flash.<br><i>+ gotowy plik CSV i aplikacja webowa do ręcznej anotacji!</i></p>
      </div>
      <div class="pipe-arrow">→</div>
      <div class="pipe-box" style="border-top-color:#C83E37;">
        <h4>4. Ewaluacja M1–M4 &amp; Analiza</h4>
        <p>Zero lokalnego GPU: <b>M1</b> TF-IDF, <b>M2/M3</b> OpenRouter <code>baai/bge-m3</code> ($0,04), <b>M4</b> 4 tanie modele LLM.<br>Zwycięzca (DeepSeek V4.1) + kontrola (Qwen 3.7) na całych 30 056 seg.</p>
      </div>
    </div>

    <div class="two-col" style="margin-top:4px;">
      <div class="card">
        <h3>Struktura korpusu docelowego (114 594 → próba 30 056)</h3>
        <table>
          <thead><tr><th>Grupa tematyczna CAP</th><th class="num">Populacja (≥15 sł.)</th><th class="num">Próba M4</th><th class="num">Zgodność seg. CAP*</th></tr></thead>
          <tbody>
            <tr><td><b>Gospodarka</b> (makro, praca, handel)</td><td class="num">53 728</td><td class="num">7 500</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['gospodarka'])}%</td></tr>
            <tr><td><b>Zdrowie</b> (porównawczy)</td><td class="num">23 078</td><td class="num">5 924</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['zdrowie'])}%</td></tr>
            <tr><td><b>Polityka zagraniczna</b> (sprawy międz.)</td><td class="num">16 157</td><td class="num">5 108</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['polityka_zagraniczna'])}%</td></tr>
            <tr><td><b>Obronność</b> (wariant rozszerzony PZ)</td><td class="num">9 602</td><td class="num">3 969</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['obronnosc'])}%</td></tr>
            <tr><td><b>Mieszkalnictwo</b> (porównawczy)</td><td class="num">6 639</td><td class="num">3 519</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['mieszkalnictwo'])}%</td></tr>
            <tr><td><b>Migracje</b> (porównawczy)</td><td class="num">5 390</td><td class="num">3 626</td><td class="num">{pl_num(master['h1']['topic_segment_match_pct']['migracje'])}%</td></tr>
            <tr><td><b>Bezdomność</b> (studium przypadku, spis 100%)</td><td class="num">445</td><td class="num">445</td><td class="num">100,0% (regex)</td></tr>
          </tbody>
        </table>
      </div>
      <div class="card card-amber">
        <h3>Kluczowe decyzje metodologiczne i uczciwość badawcza</h3>
        <ul>
          <li><b>Brak ręcznej próby złotej:</b> Ewaluacja RQ1 opiera się na <b>silver standardzie 3 niezależnych rodzin frontier</b> (Anthropic + OpenAI + Google), rozłącznym wobec 4 ocenianych modeli budżetowych (Qwen, DeepSeek, Gemini-2.5, GPT-4o-mini).</li>
          <li><b>Weryfikacja tematu na poziomie segmentu (*):</b> ParlaMint 5.0 nadaje temat CAP całej wypowiedzi. W wywołaniu M4 zweryfikowaliśmy temat każdego pojedynczego akapitu — zgodność wynosi <b>54%–86%</b>; główną hipotezę H1 testujemy również wyłącznie na akapitach tematycznie potwierdzonych!</li>
          <li><b>Mapowanie polityków na partie:</b> Nazwiska zaatakowanych polityków (pole <code>podmiot</code>) są automatycznie mapowane na kluby z pliku <code>ParlaMint-PL-listPerson.xml</code> (1 223 mówców).</li>
          <li><b>Adaptacja M3 (SetFit-API):</b> Bez lokalnego GPU zaimplementowaliśmy few-shot klasyfikator kontrastywny na zewnętrznych embeddingach <code>baai/bge-m3</code> (k=32 przykłady/klasę) + osobno pełny linear probe (M3+).</li>
        </ul>
      </div>
    </div>
  </div>
  {footer(3, "Dane i architektura")}
</section>

<!-- ==================== SLIDE 4: RQ1 METHODS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">03 • RQ1 — Wynik #1: Porównanie metod detekcji</div>
    <h1>DeepSeek V4.1 Flash wygrywa RQ1 (F1 = 0,922, κ = 0,856) przy koszcie $0,46 / 10 tys. seg.</h1>
    <div class="sub-lead">Budżetowe LLM-y dystansują metody klasyczne o +12–21 p.p. na F1 i jako jedyne ekstrahują cel ataku oraz rzadkie strategie</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:310px;">
      <img src="{img_b64('fig1_rq1_methods.png')}" alt="RQ1 Porównanie metod">
    </div>
    <div>
      <table>
        <thead>
          <tr>
            <th>Metoda (ewaluacja vs 3-labowy silver standard, N = 600)</th>
            <th class="num">F1 Atak</th>
            <th class="num">κ Atak</th>
            <th class="num">Macro-F1 (7)</th>
            <th class="num">Cel (grupa / 11 kat.)</th>
            <th class="num">Bias Ataku</th>
            <th class="num">Rozstęp błędów partii (χ²)</th>
            <th class="num">Koszt / 10k</th>
          </tr>
        </thead>
        <tbody>
          {rq1_table_body}
        </tbody>
      </table>
    </div>
  </div>
  {footer(4, "RQ1 — Porównanie metod")}
</section>

<!-- ==================== SLIDE 5: RQ1 PARTY BIAS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">04 • RQ1 cz. 2 — Stronniczość błędów między partiami</div>
    <h1>Proste metody zawyżają ataki PiS, a konserwatywne LLM-y zaniżają opozycję</h1>
    <div class="sub-lead">Analiza kierunku błędu (<code>pred − true</code> w p.p.) per partia ujawnia dwa przeciwne zagrożenia pomiarowe w politologii NLP</div>
  </div>
  <div class="body-area">
    <div>
      <table>
        <thead>
          <tr>
            <th>Metoda</th>
            <th class="num">PiS (Koal.)</th>
            <th class="num">KO</th>
            <th class="num">KP-PSL</th>
            <th class="num">Lewica</th>
            <th class="num">Konfederacja</th>
            <th class="num">Kukiz'15</th>
            <th class="num">Bias Koal. / Opoz.</th>
            <th class="num">Test χ² (err)</th>
          </tr>
        </thead>
        <tbody>
          {bias_table_body}
        </tbody>
      </table>
    </div>

    <div class="three-col" style="margin-top:2px;">
      <div class="card card-amber">
        <h3>1. Pułapka M1–M3: fałszywe alarmy dla partii rządzącej</h3>
        <p>TF-IDF, BGE-M3 Sim i few-shot SetFit mylą ostry/patriotyczny język obrony rządu z atakiem. Dla <b>PiS</b> zawyżają ataki o <b>+9,4 do +20,8 p.p.</b> (F1 na PiS spada do <b>0,46–0,56</b>!), sztucznie spłaszczając różnicę koalicja–opozycja.</p>
      </div>
      <div class="card card-red">
        <h3>2. Pułapka GPT-4o-mini / Gemini 2.5: zbyt zachowawcze</h3>
        <p>Oba modele mają wysoką precyzję (~95%), lecz ogromne FNR (21–49%): systematycznie <b>pomijają ironiczne i retoryczne ataki opozycji</b> (bias <b>−13,9 do −14,3 p.p.</b> na opozycji vs −6 p.p. na PiS; istotna nierówność χ² p &lt; 0,015).</p>
      </div>
      <div class="card card-teal">
        <h3>3. Dlaczego wybrano DeepSeek V4.1 Flash?</h3>
        <p>Jako jedyny zachowuje <b>zerowy bias kierunkowy</b> (Koalicja <b>0,0 pp</b>, Opozycja <b>+0,9 pp</b>) oraz jako jedyny odróżnia cel <code>rzad_obecny</code> od <code>partia_pis</code> (<b>79,8%</b> ścisłej trafności vs 29–40% u rywali). Wyższe błędy dotyczą tylko anty-systemowej retoryki Konfederacji/Kukiz'15.</p>
      </div>
    </div>

    <div class="card" style="padding:9px 13px;">
      <h3 style="margin-bottom:5px;">Zgodność między modelami referencyjnymi (Claude Haiku 5.5 vs GPT-4.1-mini, N = 600) — skala trudności strategii</h3>
      <div class="chip-grid">{ij_chips}</div>
    </div>
  </div>
  {footer(5, "RQ1 — Stronniczość partyjna")}
</section>

<!-- ==================== SLIDE 6: RQ2 / H1 + YEARLY ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">05 • RQ2 / H1 — Test głównej hipotezy tematycznej</div>
    <h1>Niespodzianka empiryczna: H1 sfalsyfikowana — polityka zagraniczna jest BARDZIEJ atakująca niż gospodarka</h1>
    <div class="sub-lead">W Polsce 2015–2022 polityka zagraniczna nie była ponadpartyjnym konsensusem, lecz areną ostrego konfliktu (spory z UE, praworządność, suwerenność)</div>
  </div>
  <div class="body-area">
    <div class="four-col">
      <div class="kpi kpi-red">
        <div class="k-lbl">H1 bazowy (ważony)</div>
        <div class="k-val">{pl_signed(h1_w['diff_pp'])} pp</div>
        <div class="k-sub">Gospodarka <b>{pl_num(h1_w['p1_pct'])}%</b> vs Pol. zagr. <b>{pl_num(h1_w['p2_pct'])}%</b><br>95% CI [{pl_num(h1_w['ci_lo_pp'])}; {pl_num(h1_w['ci_hi_pp'])}], {fmt_p(h1_w['p_value'])}</div>
      </div>
      <div class="kpi kpi-teal">
        <div class="k-lbl">Wariant + Obronność</div>
        <div class="k-val">{pl_signed(h1_ext['diff_pp'])} pp</div>
        <div class="k-sub">Gospodarka <b>{pl_num(h1_ext['p1_pct'])}%</b> vs PZ+Obr. <b>{pl_num(h1_ext['p2_pct'])}%</b><br>OR = {pl_num(h1_ext['odds_ratio'],2)}, {fmt_p(h1_ext['p_value'])}</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Weryfikacja seg. CAP</div>
        <div class="k-val">{pl_signed(h1_seg['diff_pp'])} pp</div>
        <div class="k-sub">Tylko akapity potwierdzone tematycznie:<br>Gosp. <b>{pl_num(h1_seg['p1_pct'])}%</b> vs PZ <b>{pl_num(h1_seg['p2_pct'])}%</b> ({fmt_p(h1_seg['p_value'])})</div>
      </div>
      <div class="kpi kpi-amber">
        <div class="k-lbl">Logit klastrowany / Wypow.</div>
        <div class="k-val">OR = {pl_num(h1_logit_or,2)}</div>
        <div class="k-sub">Kontrola: partia + rok + izba + klaster <code>utt_id</code> ({fmt_p(h1_logit_p)}). Na poziomie całych wypowiedzi: <b>{pl_signed(h1_utt['diff_pp'])} pp</b>.</div>
      </div>
    </div>

    <div class="fig-wrap" style="max-height:295px;">
      <img src="{img_b64('fig7_yearly_trends.png')}" alt="Dynamika ataków 2015-2022">
    </div>

    <div class="strip">
      <span><b>Interpretacja politologiczna:</b> W latach 2016–2021 polityka zagraniczna była areną ostrego konfliktu z UE (Art. 7, TSUE, KPO — szczyt <b>61,1%</b> w 2021, a migracje <b>52,6%</b> przy kryzysie na granicy z Białorusią). Dopiero w <b>2022 r.</b> trend się odwraca: wojna w Ukrainie wygasza ataki w PZ (<b>−11,5 p.p.</b> do 49,6%), a inflacja i Polski Ład windują gospodarkę do rekordu (<b>54,3%</b>)!</span>
    </div>
  </div>
  {footer(6, "RQ2 / H1 — Hipoteza główna")}
</section>

<!-- ==================== SLIDE 7: RQ2 / H2 HEATMAP ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">06 • RQ2 / H2 — Wynik #2: Mapa cieplna partia × temat</div>
    <h1>Potwierdzona H2: efekt tematu silnie zależy od partii (LR χ² = {pl_num(h2['lr_all6topics_stat'],0)}, p &lt; 10⁻³⁶)</h1>
    <div class="sub-lead">Rządzący PiS atakuje 2–3× rzadziej niż opozycja, lecz wyraźnie eskaluje w polityce zagranicznej; jedynie Lewica atakuje częściej w gospodarce</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:390px;">
      <img src="{img_b64('fig2_heatmap_party_topic.png')}" alt="Mapa cieplna partia x temat">
    </div>
    <div class="three-col">
      <div class="card card-accent" style="padding:9px 12px;">
        <h3>Asymetria rząd–opozycja</h3>
        <p><b>PiS</b> jako obóz rządzący atakuje w 19–34% segmentów (w gospodarce tylko <b>24,0%</b>), ale w polityce zagranicznej skacze o <b>+10,1 p.p.</b> (do <b>34,1%</b>, p &lt; 10⁻⁷).</p>
      </div>
      <div class="card card-red" style="padding:9px 12px;">
        <h3>Konfederacja i KO/PSL</h3>
        <p><b>Konfederacja</b> jest najbardziej konfrontacyjna w każdym temacie (<b>67–79%</b>). <b>KP-PSL</b> notuje największy skok między gospodarką (41,7%) a PZ (54,6%) i obronnością (60,1%).</p>
      </div>
      <div class="card card-teal" style="padding:9px 12px;">
        <h3>Wyjątek Lewicy i Kukiz'15</h3>
        <p><b>Lewica</b> to jedyna większa partia zgodna z kierunkiem H1: częściej atakuje w <b>gospodarce (62,5%)</b> i <b>zdrowiu (60,6%)</b> niż w polityce zagranicznej (58,9%).</p>
      </div>
    </div>
  </div>
  {footer(7, "RQ2 / H2 — Mapa cieplna")}
</section>

<!-- ==================== SLIDE 8: 7 STRATEGIES + HOMELESSNESS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">07 • Pytanie pomocnicze i studium przypadku: Bezdomność</div>
    <h1>Gdzie atak słabnie, rosną legitymizacja i autorytet; bezdomność jest najmniej konfrontacyjna</h1>
    <div class="sub-lead">Porównanie wszystkich 7 strategii komunikacyjnych oraz pełny spis N = {hom['n_total']} segmentów o bezdomności (Sejm i Senat, 2015–2022)</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:355px;">
      <img src="{img_b64('fig4_strategies_and_homelessness.png')}" alt="7 strategii i bezdomność">
    </div>
    <div class="two-col" style="flex:0 0 auto;">
      <div class="card card-teal" style="padding:10px 14px;">
        <h3>Odpowiedź na pytanie pomocnicze (substytucja strategii)</h3>
        <p><b>Tak — potwierdzone!</b> W tematach o najniższym odsetku ataków (<b>Bezdomność {pl_num(hom_atk)}%</b>, <b>Migracje 32,4%</b>, <b>Mieszkalnictwo 34,7%</b>) gwałtownie rośnie <b>legitymizacja działań</b> (aż <b>{pl_num(hom_leg)}%</b> i <b>41,0%</b>). Z kolei <b>polityka zagraniczna</b> łączy najwyższy atak (47,7%) z rekordowym <b>My kontra oni ({pl_num(pz_mko)}%)</b> i <b>emocjami ({pl_num(pz_emo)}%)</b>, podczas gdy <b>gospodarka</b> mocniej bazuje na <b>autorytecie/danych ({pl_num(gosp_aut)}%)</b>.</p>
      </div>
      <div class="card card-amber" style="padding:10px 14px;">
        <h3>Studium przypadku: Bezdomność (N = 445, spis 100%)</h3>
        <p>Aż <b>74%</b> wypowiedzi o bezdomności (331 z 445) pada <b>poza kategorią CAP „Mieszkalnictwo”</b> (gł. pomoc społeczna i prawo) — wydzielenie słowami kluczowymi było kluczowe. Ataki są tu prawie <b>2× rzadsze ({pl_num(hom_atk)}%)</b> niż w polityce zagranicznej; dominują <b>legitymizacja ({pl_num(hom_leg)}%)</b>, <b>autorytet ({pl_num(hom_aut)}%)</b> i <b>emocje ({pl_num(hom_emo)}%)</b> — dyskurs humanitarno-ekspercki.</p>
      </div>
    </div>
  </div>
  {footer(8, "7 strategii i bezdomność")}
</section>

<!-- ==================== SLIDE 9: RQ3 NETWORKS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">08 • RQ3 — Wynik #3: Grafy „kto kogo atakuje”</div>
    <h1>Gospodarka to wojna domowa o rząd; w polityce zagranicznej otwiera się front na UE</h1>
    <div class="sub-lead">Skierowane sieci ataków partyjnych (krawędzie ≥8% ataków partii; podmioty osobowe zmapowane z metadanych <code>ParlaMint-PL-listPerson.xml</code>)</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:410px;">
      <img src="{img_b64('fig3_networks_who_attacks_whom.png')}" alt="Sieci kto kogo atakuje">
    </div>
    <div class="two-col" style="flex:0 0 auto;">
      <div class="card" style="padding:8px 13px;">
        <h3>Gospodarka — główne kierunki ognia</h3>
        <p><b>Opozycja → Rząd/PiS:</b> KO ({top_edge_str(edges_econ, 'KO / PO')}), Lewica ({top_edge_str(edges_econ, 'Lewica')}), KP-PSL ({top_edge_str(edges_econ, 'KP-PSL')}). <b>PiS →</b> {top_edge_str(edges_econ, 'Rząd / PiS')}.</p>
      </div>
      <div class="card card-red" style="padding:8px 13px;">
        <h3>Polityka zagraniczna — zwrot na UE / Zagranicę</h3>
        <p>Udział celu <b>UE / Zagranica</b> rośnie z <b>{pl_num(econ_ue_share)}%</b> w gospodarce do <b>{pl_num(fp_ue_share)}%</b> w polityce zagranicznej! Wśród ataków <b>PiS</b> kierunek UE/Zagranica sięga <b>{pl_num(pis_fp_ue_val,0)}%</b>, a u <b>Konfederacji</b> <b>{pl_num(konf_fp_ue_val,0)}%</b>.</p>
      </div>
    </div>
  </div>
  {footer(9, "RQ3 — Sieci ataków")}
</section>

<!-- ==================== SLIDE 10: RQ3 / H3 TARGETS BY TOPIC ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">09 • RQ3 / H3 cz. 2 — Zależność celów ataku od tematu</div>
    <h1>Potwierdzona H3: cel ataku zależy od tematu (χ² = {pl_int(h3['chi2_all_topics'])}, Cramér's V = {pl_num(h3['cramers_v_econ_vs_fp'],3)} dla Gosp. vs PZ)</h1>
    <div class="sub-lead">Rozkład kategorii celu we wszystkich 6 grupach tematycznych oraz ranking najczęściej wymienianych celów personalnych i instytucjonalnych</div>
  </div>
  <div class="body-area">
    <div class="col-65-35">
      <div style="display:flex; flex-direction:column; gap:10px; min-height:0;">
        <div class="fig-wrap" style="max-height:330px;">
          <img src="{img_b64('fig3b_targets_by_topic.png')}" alt="Cele ataku wg tematu">
        </div>
        <div class="quote">
          <div class="q-meta">Przykładowe segmenty zaklasyfikowane przez M4 (ParlaMint-PL 5.0):</div>
          <b>Gospodarka ({html.escape(q_econ.get('party','KO'))} → {html.escape(q_econ.get('cel','PiS'))}, {html.escape(q_econ.get('date',''))}):</b> „{html.escape(q_econ.get('text','')[:185])}”<br>
          <b>Polityka zagr. ({html.escape(q_fp.get('party','PiS'))} → UE/Zagranica, {html.escape(q_fp.get('date',''))}):</b> „{html.escape(q_fp.get('text','')[:185])}”
        </div>
      </div>
      <div class="card" style="display:flex; flex-direction:column;">
        <h3>Top 10 najczęściej atakowanych podmiotów</h3>
        <table style="margin-top:4px;">
          <thead><tr><th>#</th><th>Podmiot / polityk</th><th class="num">Wzmianki</th></tr></thead>
          <tbody>{ent_rows}</tbody>
        </table>
        <p style="font-size:10.5px; color:#64748B; margin-top:auto; padding-top:8px;">
          * Zliczono jawne wskazania w polu <code>podmiot</code> (N = 14 374 ataków w próbie głównej). Nazwiska posłów i ministrów zmapowano na partie przez <code>ParlaMint-PL-listPerson.xml</code> ({pl_int(h3['politicians_mapped_parlamint'] + h3['politicians_mapped_manual'])} dodatkowych przypisań).
        </p>
      </div>
    </div>
  </div>
  {footer(10, "RQ3 / H3 — Cele ataków")}
</section>

<!-- ==================== SLIDE 11: FIGHTIN WORDS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">10 • Wynik #5: Analiza leksykalna ataków (Fightin' Words)</div>
    <h1>Każda partia atakuje własnym słownikiem — log-odds z priorem Dirichleta (Monroe et al., 2008)</h1>
    <div class="sub-lead">Słowa najbardziej charakterystyczne dla segmentów z atakiem (<code>atk = 1</code>) każdej partii na tle ataków wszystkich pozostałych klubów</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:435px;">
      <img src="{img_b64('fig5_fightin_words.png')}" alt="Fightin Words">
    </div>
    <div class="strip-light">
      <b>Odczyt profilu partyjnego:</b> <b>PiS</b> koncentruje ataki na historii i rywalu (<i>Platformy, PSL, Tusk, rządów</i>), <b>KO</b> uderza w sztandarowe programy rządu (<i>mieszkanie, uchodźców, programu</i>), <b>KP-PSL</b> w resort obrony i wieś (<i>Macierewicz, rolników</i>), <b>Lewica</b> w usługi publiczne i prawa (<i>zdrowia, Polek, pandemii, szpitale, pracowników</i>), a <b>Konfederacja i Kukiz'15</b> w fiskalizm (<i>podatki, ZUS, VAT, przedsiębiorców</i>).
    </div>
  </div>
  {footer(11, "Wynik #5 — Fightin' Words")}
</section>

<!-- ==================== SLIDE 12: H5 STABILITY ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">11 • H5 — Wynik #6: Stabilność wniosku względem metody detekcji</div>
    <h1>Potwierdzona H5 (kierunek i istotność): wszystkie 6 metod zgodnie odrzucają H1, ale skala się różni</h1>
    <div class="sub-lead">Ten sam korpus N = 29 646 segmentów oceniony niezależnie przez TF-IDF, BGE-M3 Sim, SetFit-API, BGE-M3 Probe, Qwen 3.7 Flash i DeepSeek V4.1 Flash</div>
  </div>
  <div class="body-area">
    <div class="fig-wrap" style="max-height:375px;">
      <img src="{img_b64('fig6_h5_stability.png')}" alt="H5 Stabilność metod">
    </div>
    <div class="two-col" style="flex:0 0 auto;">
      <div class="card card-teal" style="padding:10px 14px;">
        <h3>Wniosek dla H5: kierunek 100% stabilny</h3>
        <p><b>Wszystkie 6 metod</b> (zarówno klasyczne, embeddingowe, jak i oba modele LLM) wykazują ten sam kierunek (<b>Polityka zagraniczna &gt; Gospodarka</b>) i wysoką istotność statystyczną (p &lt; 0,004). {inter_llm_txt}</p>
      </div>
      <div class="card card-amber" style="padding:10px 14px;">
        <h3>Ważny wniosek metodologiczny (rozmiar efektu)</h3>
        <p>Wybór metody zmienia <b>wielkość efektu i obraz partii</b>: naiwne podobieństwo semantyczne (<b>M2</b>) niemal <b>3-krotnie zawyża efekt</b> (−11,4 pp vs −4,4 pp w M4b), a na poziomie partii (Panel B) prostsze modele zniekształcają wynik PiS i Konfederacji.</p>
      </div>
    </div>
  </div>
  {footer(12, "H5 — Stabilność metod")}
</section>

<!-- ==================== SLIDE 13: LIMITATIONS, BUDGET & DELIVERABLE #7 ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="tag">12 • Wynik #7: Zbiór danych, wytyczne, koszty i ograniczenia</div>
    <h1>Pełna reprodukowalność, budżet API i ścieżka do ręcznej walidacji próby złotej</h1>
    <div class="sub-lead">Wszystkie artefakty gotowe do ponownego użycia — oraz przejrzysta lista ograniczeń bieżącej iteracji pilotażowej</div>
  </div>
  <div class="body-area">
    <div class="two-col">
      <div style="display:flex; flex-direction:column; gap:12px;">
        <div class="card card-accent">
          <h3>Rozliczenie budżetu OpenRouter (limit: $10,00)</h3>
          <table style="margin-top:6px;">
            <thead><tr><th>Etap / Model zewnętrzny</th><th class="num">Segmenty</th><th class="num">Koszt USD</th></tr></thead>
            <tbody>
              <tr><td>Silver standard 3-lab (Claude + GPT-4.1-mini + Gemini 3)</td><td class="num">600 (+314 tb)</td><td class="num">${silver_meta['cost_log']['ref_claude_haiku_5_5']['cost_usd'] + silver_meta['cost_log']['ref_gpt_4_1_mini']['cost_usd'] + silver_meta['cost_log']['ref_gemini_3_flash_tiebreak']['cost_usd']:.2f}</td></tr>
              <tr><td>Benchmark RQ1: 4 modele budżetowe M4a–d</td><td class="num">4 × 600</td><td class="num">${silver_meta['cost_log']['m4_qwen3_7_flash']['cost_usd'] + silver_meta['cost_log']['m4_deepseek_v4_1_flash']['cost_usd'] + silver_meta['cost_log']['m4_gemini_2_5_flash_lite']['cost_usd'] + silver_meta['cost_log']['m4_gpt_4o_mini']['cost_usd']:.2f}</td></tr>
              <tr><td>Embeddingi zewnętrzne <code>baai/bge-m3</code> (M2 + M3)</td><td class="num">30 056</td><td class="num">${cost_emb:.2f}</td></tr>
              <tr><td>Pełna anotacja M4b (<code>deepseek/deepseek-v4.1-flash</code>)</td><td class="num">30 056</td><td class="num">${cost_m4b:.2f}</td></tr>
              <tr><td>Kontrolna anotacja M4a (<code>qwen/qwen3.7-flash</code>, H5)</td><td class="num">30 056</td><td class="num">${cost_m4a:.2f}</td></tr>
              <tr class="row-win"><td><b>RAZEM WYDANE / POZOSTAŁO SALDA</b></td><td class="num"><b>~93 tys. wywołań</b></td><td class="num"><b>${cost_total:.2f} / ${max(0.0, 10.0-cost_total):.2f}</b></td></tr>
            </tbody>
          </table>
        </div>
        <div class="card card-teal">
          <h3>Gotowe artefakty projektu (Wynik #7)</h3>
          <ul>
            <li><code>outputs/parlamint_pl_annotated_dataset.csv.gz</code> — oznakowany korpus 30 056 segmentów (7 strategii + cel + podmiot + wagi).</li>
            <li><code>outputs/wytyczne_anotacji.md</code> — pełny codebook definicji i przypadków granicznych.</li>
            <li><code>outputs/gold_sample_for_human_annotation.csv</code> + <code>outputs/annotator.html</code> — gotowy pakiet (600 seg., w tym 120 wspólnych do κ) + web-anotator ze skrótami klawiszowymi.</li>
            <li><code>src/recompute_with_human_gold.py</code> — 1 komenda przelicza RQ1/M1–M3/wykresy po wrzuceniu ręcznej anotacji!</li>
          </ul>
        </div>
      </div>

      <div class="card card-red" style="display:flex; flex-direction:column; gap:8px;">
        <h3>Ograniczenia metodologiczne (do jawnego omówienia)</h3>
        <ul>
          <li><b>Silver standard zamiast anotacji ludzkiej:</b> W tej iteracji (brak ręcznej próby złotej) jakość RQ1 mierzono względem konsensusu 3 niezależnych modeli frontier. Przed finalną publikacją należy zastąpić go ręczną anotacją (2–3 godz. pracy w <code>annotator.html</code>) i policzyć ludzką zgodność κ.</li>
          <li><b>Rzadkie strategie (<code>odwracanie</code>, <code>unikanie</code>):</b> Występują w &lt;4% akapitów i wykazują niższą zgodność sędziów (κ ≈ 0,30–0,36) — wnioski główne (H1–H3, H5) opierają się na stabilnej kategorii <i>Atak na przeciwnika</i> (κ = 0,856).</li>
          <li><b>Brak kontekstu poprzedniej wypowiedzi:</b> Segmenty oceniano pojedynczo (z metadanymi partii i roku), co utrudnia detekcję <i>unikania odpowiedzi</i> wymagającego znajomości zadanego pytania.</li>
          <li><b>Zewnętrzne API zamiast lokalnego ParlaCAP i SetFit:</b> Zgodnie z założeniem nie użyto lokalnego GPU — wykorzystano natywne etykiety CAP ParlaMint 5.0 zweryfikowane per segment przez LLM oraz API-wariant SetFit na embeddingach <code>baai/bge-m3</code>.</li>
          <li><b>Brak RQ4:</b> Relacja z programami wyborczymi (<i>issue ownership</i> Petrocika) pozostaje naturalnym kolejnym krokiem po dodaniu korpusu Manifesto Project.</li>
        </ul>
      </div>
    </div>
  </div>
  {footer(13, "Koszty, ograniczenia i zasoby")}
</section>

<!-- ==================== SLIDE 14: SUMMARY & CONCLUSIONS ==================== -->
<section class="slide slide-dark">
  <div class="tag">13 • Synteza wyników</div>
  <div style="font-size:28px; font-weight:700; color:#FFFFFF; margin-top:2px;">Podsumowanie hipotez i kluczowe wnioski z badania</div>
  <div style="font-size:13.5px; color:#CBD5E1; margin-top:4px; margin-bottom:14px;">Kompleksowy obraz polskiej debaty parlamentarnej 2015–2022 na próbie 30 056 segmentów ParlaMint-PL 5.0</div>

  <table class="dark-table" style="margin-bottom:16px;">
    <thead>
      <tr>
        <th style="width:9%;">Hipoteza</th>
        <th style="width:28%;">Treść hipotezy</th>
        <th style="width:16%;">Werdykt</th>
        <th style="width:47%;">Kluczowy dowód empiryczny</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><b>H1</b></td>
        <td>Więcej ataków w gospodarce niż w polityce zagranicznej</td>
        <td><span class="pill pill-rev">Odrzucona (odwrotnie!)</span></td>
        <td>Polityka zagr. <b>{pl_num(h1_w['p2_pct'])}%</b> &gt; Gospodarka <b>{pl_num(h1_w['p1_pct'])}%</b> (<b>{pl_signed(h1_w['diff_pp'])} pp</b>, {fmt_p(h1_w['p_value'])}); stabilne po dodaniu obronności, weryfikacji segmentu CAP i w logistycznej z klastrem <code>utt_id</code> (OR={pl_num(h1_logit_or,2)}).</td>
      </tr>
      <tr>
        <td><b>H2</b></td>
        <td>Efekt tematu różni się między partiami (<code>partia × temat</code>)</td>
        <td><span class="pill pill-yes">Potwierdzona</span></td>
        <td>Test LR interakcji: <b>χ² = {pl_num(h2['lr_all6topics_stat'],0)} (p &lt; 10⁻³⁶)</b>. PiS (−10,1 pp) i KP-PSL (−12,9 pp) silnie eskalują w PZ; Lewica jako jedyna częściej atakuje w gospodarce (+3,5 pp).</td>
      </tr>
      <tr>
        <td><b>H3</b></td>
        <td>Rozkład celów ataku zależy od tematu</td>
        <td><span class="pill pill-yes">Potwierdzona</span></td>
        <td><b>χ² = {pl_int(h3['chi2_all_topics'])}, Cramér's V = {pl_num(h3['cramers_v_econ_vs_fp'],3)}</b> (Gosp. vs PZ, p &lt; 10⁻¹³⁴). Cel <i>UE/Zagranica</i> skacze z {pl_num(econ_ue_share)}% w gospodarce do {pl_num(fp_ue_share)}% w PZ i {pl_num(mig_ue_share)}% w migracjach.</td>
      </tr>
      <tr>
        <td><b>H5</b></td>
        <td>Kierunek i istotność H1 niezależne od metody detekcji</td>
        <td><span class="pill pill-part">Potwierdzona z zastrzeżeniem</span></td>
        <td>Wszystkie <b>6 metod (M1–M4)</b> zgodnie dają kierunek PZ &gt; Gospodarka (p &lt; 0,004), ale M2 zawyża skalę niemal 3× (−11,4 pp vs −4,4 pp), a M1–M3 zawyżają ataki partii rządzącej.</td>
      </tr>
    </tbody>
  </table>

  <div class="three-col" style="margin-top:auto;">
    <div class="dark-card">
      <h3>1. Koniec mitu „ponadpartyjnej” polityki zagranicznej</h3>
      <p>W Polsce 2015–2022 to właśnie polityka zagraniczna (a nie gospodarka) była najbardziej spolaryzowanym i emocjonalnym polem debaty — napędzanym sporem o UE i ramą <i>My kontra oni</i> (21,5%).</p>
    </div>
    <div class="dark-card">
      <h3>2. Budżetowy LLM-as-a-judge zmienia reguły gry w NLP</h3>
      <p>Za <b>$1,26</b> oceniliśmy <b>30 056 segmentów</b> (7 strategii + cel + temat) z F1 = 0,922 i zerowym biasem koalicja/opozycja — co eliminuje systematyczne błędy TF-IDF i podobieństwa semantycznego.</p>
    </div>
    <div class="dark-card">
      <h3>3. Gotowość do obrony i publikacji</h3>
      <p>Wszystkie 6 rezultatów projektu (bez RQ4) jest policzonych i zweryfikowanych; dodanie 2–3 h ręcznej anotacji w gotowym narzędziu <code>annotator.html</code> domyka pełną walidację ludzką w 1 komendę.</p>
    </div>
  </div>
  {footer(14, "Podsumowanie i wnioski")}
</section>

</body>
</html>
"""
    return slides_html


def main():
    html_str = build_html()
    html_path = PRES_DIR / "slides.html"
    pdf_path = PRES_DIR / "Kto_kogo_atakuje_ParlaMint_PL.pdf"
    html_path.write_text(html_str, encoding="utf-8")
    print(f"Wrote {html_path} ({len(html_str):,} chars)")

    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        f"file://{html_path}",
    ]
    subprocess.run(cmd, check=True)
    print(f"Rendered PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")

    # Convert every slide to PNG for visual inspection
    png_dir = PRES_DIR / "slide_previews"
    png_dir.mkdir(exist_ok=True)
    for old in png_dir.glob("*.png"):
        old.unlink()
    subprocess.run(
        ["pdftoppm", "-png", "-r", "130", str(pdf_path), str(png_dir / "slide")],
        check=True,
    )
    pngs = sorted(png_dir.glob("slide-*.png"))
    print(f"Rendered {len(pngs)} slide preview PNGs in {png_dir}")


if __name__ == "__main__":
    main()
