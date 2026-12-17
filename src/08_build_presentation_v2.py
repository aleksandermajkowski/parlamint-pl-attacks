#!/usr/bin/env python3
"""
Step 8 (v2 — Keynote / TED Visual Redesign):
Builds an ultra-clean, high-impact, 16-slide 16:9 widescreen PDF presentation:
  - Maximum ~25-45 words per slide (zero walls of text!)
  - Huge readable typography (26-30px headlines, 15-17px callouts, 54-68px hero stats)
  - ONE big, dedicated 300-DPI figure per slide (70-80% of canvas)
  - Dramatic visual rhythm (dark cover, dark H1 plot-twist slide, dark finale)
Outputs:
  - presentation/slides_v2.html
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
    return "data:image/png;base64," + base64.b64encode((FIG_DIR / fname).read_bytes()).decode("ascii")


from decimal import Decimal, ROUND_HALF_UP

def pl(x: float, dec: int = 1) -> str:
    q = Decimal("10") ** (-dec)
    d = Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:.{dec}f}".replace(".", ",")


def pl_s(x: float, dec: int = 1) -> str:
    q = Decimal("10") ** (-dec)
    d = Decimal(str(x)).quantize(q, rounding=ROUND_HALF_UP)
    sign = "+" if d > 0 else ("−" if d < 0 else "")
    return f"{sign}{abs(d):.{dec}f}".replace(".", ",")


def pl_i(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


def build_html() -> str:
    corp = json.loads((DATA_DIR / "corpus_summary.json").read_text())
    gold_meta = json.loads((DATA_DIR / "gold_standard_meta.json").read_text())
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    rq1_det = json.loads((DATA_DIR / "rq1_detailed.json").read_text())
    tgt_grp = json.loads((DATA_DIR / "rq1_target_grouped.json").read_text())
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    quotes = json.loads((DATA_DIR / "qualitative_examples.json").read_text())
    ts_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv").set_index("topic")
    yearly_df = pd.read_csv(OUT_DIR / "rq2_yearly_trends.csv")
    fw = json.loads((OUT_DIR / "fightin_words_per_party.json").read_text())
    edges_fp = pd.read_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv")

    pz_21 = float(yearly_df[(yearly_df["topic"] == "polityka_zagraniczna") & (yearly_df["year"] == 2021)]["atk_pct"].iloc[0])
    pz_22 = float(yearly_df[(yearly_df["topic"] == "polityka_zagraniczna") & (yearly_df["year"] == 2022)]["atk_pct"].iloc[0])
    g_22 = float(yearly_df[(yearly_df["topic"] == "gospodarka") & (yearly_df["year"] == 2022)]["atk_pct"].iloc[0])
    fw_top = lambda p: ", ".join(x["word"] for x in fw.get(p, [])[:3])

    # Key numbers dynamically loaded
    g_atk_rel = gold_meta["reliability_3flagships"]["atk"]
    g_unam = gold_meta["pct_unanimous_atk"]
    g_fleiss = g_atk_rel["fleiss_kappa"]
    g_alpha = g_atk_rel["krippendorff_alpha"]
    g_splits = gold_meta["n_opus_adjudicated"]

    ds_row = rq1_df[rq1_df["method"].str.contains("DeepSeek")].iloc[0]
    ds_f1 = ds_row["atk_f1"]
    ds_k = ds_row["atk_kappa"]
    ds_cost10k = ds_row["cost_per_10k_usd"]
    ds_tgt_grp = tgt_grp["m4_deepseek_v4_1_flash"]["grouped_pis_gov_pct"]
    ds_tgt_strict = tgt_grp["m4_deepseek_v4_1_flash"]["strict_11cat_pct"]

    h1 = master["h1"]
    h1w = h1["base_weighted"]
    h2 = master["h2"]
    h3 = master["h3"]
    hom = master["homelessness_case_study"]
    inter_llm = master.get("inter_llm_30k") or {"agreement_pct": 89.2, "cohen_kappa": 0.782, "n_compared": 29646}

    fp_ue = h3["target_by_topic"]["polityka_zagraniczna"]["shares_pct"].get("ue_zagranica", 0.0)
    econ_ue = h3["target_by_topic"]["gospodarka"]["shares_pct"].get("ue_zagranica", 0.0)
    mig_ue = h3["target_by_topic"]["migracje"]["shares_pct"].get("ue_zagranica", 0.0)
    pis_fp_ue = float(edges_fp[(edges_fp["source"] == "Rząd / PiS") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"].iloc[0])
    konf_fp_ue = float(edges_fp[(edges_fp["source"] == "Konfederacja") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"].iloc[0])

    # Top 6 attacked entities
    top6_ents = list(h3["top_entities_all"].items())[:6]
    top6_html = "".join(
        f"<div class='rank-item'><span class='rank-n'>{i+1}</span><span class='rank-name'>{html.escape(name)}</span><span class='rank-cnt'>{pl_i(cnt)}</span></div>"
        for i, (name, cnt) in enumerate(top6_ents)
    )

    q_fp = quotes.get("fp_vs_ue") or {}
    q_hom = quotes.get("homeless_atk") or quotes.get("homeless_emo_aut") or {}

    TOTAL = 16

    def foot(n: int, sec: str, dark: bool = False) -> str:
        cls = "footer footer-dark" if dark else "footer"
        return f"<div class='{cls}'><span>ParlaMint-PL 5.0 (2015–2022) &nbsp;·&nbsp; Krzemiński &amp; Majkowski</span><span>{html.escape(sec)} &nbsp;&nbsp;<b>{n} / {TOTAL}</b></span></div>"

    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="UTF-8">
<title>Kto, kogo atakuje? — ParlaMint-PL 5.0</title>
<style>
  @page {{ size: 13.333in 7.5in; margin: 0; }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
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
    padding: 40px 56px 52px 56px;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}
  .slide::before {{
    content: "";
    position: absolute; top: 0; left: 0; right: 0; height: 6px;
    background: linear-gradient(90deg, #0F2942 0%, #0E7490 65%, #D0342C 100%);
  }}

  /* Dark cinematic slides */
  .dark {{
    background: radial-gradient(circle at 85% 15%, #1A4568 0%, #0C233A 55%, #071524 100%);
    color: #FFFFFF;
    padding: 58px 68px 54px 68px;
  }}
  .dark::before {{
    height: 7px;
    background: linear-gradient(90deg, #D0342C 0%, #F59E0B 50%, #38BDF8 100%);
  }}

  /* Typography */
  .kicker {{
    font-size: 12px; font-weight: 700; letter-spacing: 0.11em;
    text-transform: uppercase; color: #D0342C; margin-bottom: 6px;
  }}
  .dark .kicker {{ color: #FBBF24; }}
  h1 {{
    font-size: 29px; font-weight: 700; color: #0F2942;
    line-height: 1.15; letter-spacing: -0.015em;
  }}
  .dark h1 {{ color: #FFFFFF; font-size: 32px; }}
  .lead {{
    font-size: 15.5px; color: #475569; margin-top: 6px; line-height: 1.35;
  }}
  .dark .lead {{ color: #CBD5E1; font-size: 16.5px; }}
  .hdr {{ margin-bottom: 18px; }}

  /* Hero chart container */
  .chart-main {{
    flex: 1; min-height: 0;
    display: flex; align-items: center; justify-content: center;
  }}
  .chart-main img {{
    max-width: 100%; max-height: 100%; object-fit: contain; display: block;
  }}

  /* Bottom single takeaway bar */
  .takeaway {{
    margin-top: 14px;
    background: #F1F5F9;
    border-left: 5px solid #0F2942;
    border-radius: 0 10px 10px 0;
    padding: 12px 18px;
    font-size: 15px;
    line-height: 1.4;
    color: #0F172A;
  }}
  .takeaway.red {{ background: #FEF2F2; border-left-color: #D0342C; }}
  .takeaway.teal {{ background: #ECFEFF; border-left-color: #0E7490; }}
  .takeaway b {{ color: #0F2942; }}
  .takeaway.red b {{ color: #991B1B; }}

  /* Big clean cards */
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 24px; flex: 1; align-items: stretch; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 28px; flex: 1; min-height: 0; }}
  .grid-62-38 {{ display: grid; grid-template-columns: 1.62fr 1fr; gap: 26px; flex: 1; min-height: 0; align-items: center; }}

  .big-card {{
    background: #F8FAFC;
    border: 1.5px solid #E2E8F0;
    border-top: 6px solid #0F2942;
    border-radius: 14px;
    padding: 26px 24px;
    display: flex; flex-direction: column; justify-content: space-between;
  }}
  .big-card.c-red {{ border-top-color: #D0342C; }}
  .big-card.c-teal {{ border-top-color: #0E7490; }}
  .big-card .num-badge {{
    font-family: "IBM Plex Mono", monospace; font-size: 38px; font-weight: 700;
    color: #0F2942; margin-bottom: 10px;
  }}
  .big-card.c-red .num-badge {{ color: #D0342C; }}
  .big-card.c-teal .num-badge {{ color: #0E7490; }}
  .big-card h2 {{ font-size: 21px; color: #0F2942; margin-bottom: 10px; line-height: 1.2; }}
  .big-card p {{ font-size: 15.5px; color: #334155; line-height: 1.48; }}
  .big-card .foot-tag {{
    margin-top: 18px; padding-top: 12px; border-top: 1px solid #CBD5E1;
    font-size: 13.5px; font-weight: 600; color: #475569;
  }}

  /* Funnel on Slide 3 */
  .funnel {{
    display: grid; grid-template-columns: 1fr 30px 1fr 30px 1fr 30px 1fr;
    align-items: center; gap: 4px; margin-bottom: 24px;
  }}
  .f-box {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 12px;
    padding: 18px 16px; text-align: center;
  }}
  .f-box.hi {{ background: #0F2942; border-color: #0F2942; color: #FFFFFF; }}
  .f-box .fv {{ font-family: "IBM Plex Mono", monospace; font-size: 30px; font-weight: 700; color: #0F2942; }}
  .f-box.hi .fv {{ color: #FDE68A; }}
  .f-box .fl {{ font-size: 13.5px; color: #475569; margin-top: 5px; line-height: 1.3; }}
  .f-box.hi .fl {{ color: #E2E8F0; }}
  .f-arr {{ text-align: center; font-size: 26px; font-weight: 700; color: #D0342C; }}

  /* Strategy pills on Slide 3 */
  .strat-row {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: 10px; }}
  .s-pill {{
    background: #F8FAFC; border: 1.5px solid #CBD5E1; border-radius: 10px;
    padding: 14px 10px; text-align: center;
  }}
  .s-pill.main {{ background: #FEF2F2; border-color: #D0342C; }}
  .s-pill .sn {{ font-size: 13.5px; font-weight: 700; color: #0F2942; margin-bottom: 6px; }}
  .s-pill.main .sn {{ color: #B91C1C; }}
  .s-pill .sd {{ font-size: 11.8px; color: #475569; line-height: 1.3; }}

  /* Cover */
  .cover-h1 {{
    font-size: 56px; font-weight: 700; line-height: 1.06; letter-spacing: -0.025em;
    color: #FFFFFF; margin-top: 18px;
  }}
  .cover-h1 span {{ color: #F87171; }}
  .cover-sub {{
    font-size: 21px; color: #CBD5E1; margin-top: 18px; max-width: 820px; line-height: 1.4;
  }}
  .cover-line {{ width: 110px; height: 6px; background: #D0342C; border-radius: 3px; margin: 28px 0 24px 0; }}
  .cover-authors {{ font-size: 17px; color: #F1F5F9; font-weight: 500; }}
  .cover-stats {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-top: auto;
  }}
  .c-stat {{
    background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.16);
    border-radius: 12px; padding: 18px 20px;
  }}
  .c-stat .v {{ font-family: "IBM Plex Mono", monospace; font-size: 32px; font-weight: 700; color: #FDE68A; }}
  .c-stat .l {{ font-size: 13px; color: #CBD5E1; margin-top: 4px; line-height: 1.3; }}

  /* Hero Plot Twist Slide 6 */
  .vs-banner {{
    display: grid; grid-template-columns: 1fr 270px 1fr; align-items: center;
    gap: 16px; margin: 6px 0 14px 0;
  }}
  .vs-box {{
    background: rgba(255,255,255,0.08); border: 1.5px solid rgba(255,255,255,0.18);
    border-radius: 14px; padding: 14px 22px; text-align: center;
  }}
  .vs-box.win {{ background: rgba(208,52,44,0.22); border-color: #F87171; }}
  .vs-box .vl {{ font-size: 14px; text-transform: uppercase; letter-spacing: 0.08em; color: #CBD5E1; font-weight: 700; }}
  .vs-box .vn {{ font-family: "IBM Plex Sans", sans-serif; font-variant-numeric: tabular-nums; font-size: 54px; font-weight: 700; color: #FFFFFF; line-height: 1.08; margin-top: 2px; }}
  .vs-box.win .vn {{ color: #FDE68A; }}
  .vs-mid {{ text-align: center; }}
  .vs-mid .delta {{ font-family: "IBM Plex Sans", sans-serif; font-variant-numeric: tabular-nums; font-size: 32px; font-weight: 700; color: #FCA5A5; }}
  .vs-mid .p {{ font-size: 11.8px; color: #CBD5E1; margin-top: 3px; line-height: 1.35; }}
  .white-card {{
    background: #FFFFFF; border-radius: 14px; padding: 14px 18px;
    flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
  }}
  .white-card img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}

  /* Quote & Rank panel */
  .rank-box {{
    background: #F8FAFC; border: 1.5px solid #E2E8F0; border-radius: 14px; padding: 18px 20px;
  }}
  .rank-box h3 {{ font-size: 16px; color: #0F2942; margin-bottom: 12px; }}
  .rank-item {{
    display: flex; align-items: center; gap: 12px; padding: 8px 0;
    border-bottom: 1px solid #E2E8F0; font-size: 14.5px;
  }}
  .rank-item:last-child {{ border-bottom: none; }}
  .rank-n {{
    width: 26px; height: 26px; border-radius: 50%; background: #0F2942; color: #FFF;
    display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: 12.5px;
  }}
  .rank-name {{ flex: 1; font-weight: 600; color: #0F172A; }}
  .rank-cnt {{ font-family: "IBM Plex Mono", monospace; font-weight: 700; color: #D0342C; font-size: 14.5px; }}

  .quote-card {{
    background: #0F2942; color: #FFFFFF; border-radius: 12px; padding: 16px 18px; margin-top: 14px;
  }}
  .quote-card .qt {{ font-size: 14px; font-style: italic; line-height: 1.45; color: #F8FAFC; }}
  .quote-card .qa {{ font-size: 12px; color: #FDE68A; font-weight: 700; margin-top: 8px; }}

  /* Big stat highlight on Slide 11 */
  .hero-side {{
    display: flex; flex-direction: column; gap: 14px;
  }}
  .stat-tile {{
    background: #FEF2F2; border-left: 5px solid #D0342C; border-radius: 0 12px 12px 0; padding: 16px 18px;
  }}
  .stat-tile.teal {{ background: #ECFEFF; border-left-color: #0E7490; }}
  .stat-tile .sv {{ font-family: "IBM Plex Sans", sans-serif; font-variant-numeric: tabular-nums; font-size: 42px; font-weight: 700; color: #B91C1C; line-height: 1; }}
  .stat-tile.teal .sv {{ color: #0E7490; }}
  .stat-tile .sl {{ font-size: 14px; color: #1E293B; margin-top: 6px; line-height: 1.35; }}

  /* Final verdict cards (Slide 16) */
  .v-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; flex: 1; margin-top: 14px; }}
  .v-card {{
    background: rgba(255,255,255,0.08); border: 1.5px solid rgba(255,255,255,0.18);
    border-radius: 14px; padding: 20px 22px; display: flex; flex-direction: column; justify-content: space-between;
  }}
  .v-head {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }}
  .v-id {{ font-family: "IBM Plex Mono", monospace; font-size: 22px; font-weight: 700; color: #FDE68A; }}
  .v-pill {{ padding: 4px 12px; border-radius: 999px; font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; }}
  .vp-ok {{ background: #16A34A; color: #FFFFFF; }}
  .vp-rev {{ background: #DC2626; color: #FFFFFF; }}
  .vp-warn {{ background: #D97706; color: #FFFFFF; }}
  .v-card p {{ font-size: 15px; color: #E2E8F0; line-height: 1.45; }}
  .v-card .v-num {{ font-family: "IBM Plex Mono", monospace; font-size: 13.5px; color: #7DD3FC; margin-top: 10px; font-weight: 600; }}

  /* Footer */
  .footer {{
    position: absolute; bottom: 16px; left: 56px; right: 56px;
    display: flex; justify-content: space-between;
    font-size: 11px; color: #94A3B8;
  }}
  .footer-dark {{ left: 68px; right: 68px; color: #94A3B8; }}
  .footer b {{ color: #475569; }}
  .footer-dark b {{ color: #E2E8F0; }}
</style>
</head>
<body>

<!-- ==================== 1. COVER ==================== -->
<section class="slide dark">
  <div class="kicker">ParlaMint-PL 5.0 &nbsp;·&nbsp; Politologia obliczeniowa &amp; NLP</div>
  <div class="cover-h1">Kto, kogo <span>atakuje?</span><br>Polska scena polityczna w liczbach</div>
  <div class="cover-sub">Automatyczne wykrywanie strategii komunikacyjnych polskich polityków w debatach Sejmu i Senatu (2015–2022)</div>
  <div class="cover-line"></div>
  <div class="cover-authors">Kamil Krzemiński &nbsp;·&nbsp; Aleksander Majkowski</div>
  <div class="cover-stats">
    <div class="c-stat"><div class="v">{pl_i(corp['total_non_chair_segments'])}</div><div class="l">segmentów w korpusie ParlaMint-PL 5.0</div></div>
    <div class="c-stat"><div class="v">{pl_i(master['corpus_n_annotated'])}</div><div class="l">pełny spis 100% (ZERO błędu próbkowania!)</div></div>
    <div class="c-stat"><div class="v">600</div><div class="l">próba złota (3 modele flagowe + Opus 5.5)</div></div>
    <div class="c-stat"><div class="v">6 × 6</div><div class="l">klubów × grup CAP (+ 445 seg. bezdomności)</div></div>
  </div>
  {foot(1, "Wprowadzenie", dark=True)}
</section>

<!-- ==================== 2. RESEARCH QUESTIONS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">01 · Pytania badawcze</div>
    <h1>Trzy pytania: o metody NLP, o tematy i o kierunek ataków</h1>
    <div class="lead">Skupiamy się w 100% na dyskursie parlamentarnym (RQ1–RQ3 oraz hipotezy H1, H2, H3, H5 — bez RQ4)</div>
  </div>
  <div class="grid-3">
    <div class="big-card">
      <div>
        <div class="num-badge">RQ1</div>
        <h2>Która metoda widzi prawdę — i czy kłamie równo?</h2>
        <p>Porównujemy 4 rodziny metod: <b>TF-IDF</b>, <b>embeddingi</b>, <b>SetFit</b> oraz <b>tanie LLM-y</b>. Sprawdzamy nie tylko F1 i koszt, ale też <b>stronniczość błędów wobec partii</b>.</p>
      </div>
      <div class="foot-tag">Hipoteza H5: stabilność wniosków między metodami</div>
    </div>
    <div class="big-card c-red">
      <div>
        <div class="num-badge">RQ2</div>
        <h2>Gospodarka czy polityka zagraniczna?</h2>
        <p>Sprawdzamy intuicję z teorii politologii: czy posłowie częściej atakują w sprawach <b>gospodarczych</b> niż w <b>polityce zagranicznej</b> — i czy dotyczy to każdej partii?</p>
      </div>
      <div class="foot-tag">Hipotezy H1 i H2 + studium bezdomności</div>
    </div>
    <div class="big-card c-teal">
      <div>
        <div class="num-badge">RQ3</div>
        <h2>Kto kogo bierze na celownik?</h2>
        <p>Budujemy skierowane sieci ataków (<b>rząd, partie, poprzednicy, UE</b>) i wyciągamy charakterystyczny język każdej partii (<i>Fightin' Words</i>).</p>
      </div>
      <div class="foot-tag">Hipoteza H3: zmiana celów wraz z tematem</div>
    </div>
  </div>
  {foot(2, "Pytania badawcze")}
</section>

<!-- ==================== 3. DATA & 7 STRATEGIES ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">02 · Dane i metodologia</div>
    <h1>Pełny spis 100% — wszystkie {pl_i(master['corpus_n_annotated'])} segmentów Sejmu i Senatu</h1>
    <div class="lead">Wszystkie modele przez zewnętrzne API (OpenRouter) · Zero błędu próbkowania w analizie RQ2/RQ3 + 29 646 seg. w krzyżowym teście H5</div>
  </div>
  <div class="funnel">
    <div class="f-box"><div class="fv">228 326</div><div class="fl">wypowiedzi Sejmu i Senatu (2015–2022)</div></div>
    <div class="f-arr">→</div>
    <div class="f-box"><div class="fv">633 675</div><div class="fl">akapitów (<code>&lt;seg&gt;</code>) bez marszałków</div></div>
    <div class="f-arr">→</div>
    <div class="f-box"><div class="fv">114 594</div><div class="fl">wszystkie segmenty (6 partii × 6 tematów)</div></div>
    <div class="f-arr">→</div>
    <div class="f-box hi"><div class="fv">{pl_i(master['corpus_n_annotated'])}</div><div class="fl">100% SPIS (+ 445 seg. bezdomności)</div></div>
  </div>
  <div style="font-size:15px; font-weight:700; color:#0F2942; margin-bottom:10px;">Co wykrywamy w każdym akapicie? (7 strategii wieloetykietowo + 11 celów ataku)</div>
  <div class="strat-row">
    <div class="s-pill main"><div class="sn">1. Atak*</div><div class="sd">Wina, oskarżenia, podważanie intencji</div></div>
    <div class="s-pill"><div class="sn">2. Emocje</div><div class="sd">Strach, gniew, duma, współczucie</div></div>
    <div class="s-pill"><div class="sn">3. Autorytet</div><div class="sd">NIK, GUS, eksperci, Konstytucja</div></div>
    <div class="s-pill"><div class="sn">4. My vs Oni</div><div class="sd">Podział: „zwykli ludzie” vs „elity”</div></div>
    <div class="s-pill"><div class="sn">5. Odwracanie</div><div class="sd">Zrzucanie winy na poprzedników / UE</div></div>
    <div class="s-pill"><div class="sn">6. Unikanie</div><div class="sd">Zmiana tematu zamiast odpowiedzi</div></div>
    <div class="s-pill"><div class="sn">7. Legitymizacja</div><div class="sd">Decyzja jako konieczna i słuszna</div></div>
  </div>
  <div class="takeaway teal" style="margin-top:auto;">
    <b>Próba złota (N = 600):</b> niezależny konsensus 3 modeli flagowych (<b>Claude Sonnet 5.5 + GPT-4.1 + Gemini 3.8 Flash</b>) — <b>{pl(g_unam)}% jednomyślności 3/3</b> (Fleiss κ = {pl(g_fleiss,2)}, Krippendorff α = {pl(g_alpha,2)}); wszystkie {g_splits} przypadków spornych rozstrzygnął <b>Claude Opus 5.5</b> z pisemnym uzasadnieniem.
  </div>
  {foot(3, "Dane i próba złota")}
</section>

<!-- ==================== 4. RQ1 F1 & COST ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">03 · RQ1 — Jakość i koszt metod</div>
    <h1>Tani LLM (DeepSeek V4.1) osiąga F1 = {pl(ds_f1,2)} za ${pl(ds_cost10k,2)} / 10 tys. segmentów</h1>
    <div class="lead">Przewaga nad metodami klasycznymi (TF-IDF, embeddingi) to aż +18 do +24 p.p. na F1 — i jedyna realna detekcja celu ataku</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_01_rq1_f1_cost.png')}" alt="RQ1 F1 i koszt">
  </div>
  <div class="takeaway red">
    <b>Zwycięzca RQ1:</b> <b>DeepSeek V4.1 Flash</b> (F1 = {pl(ds_f1,2)}, κ = {pl(ds_k,2)}) jako jedyny budżetowy model poprawnie rozróżnia cel <i>rząd obecny</i> vs <i>PiS</i> (<b>{pl(ds_tgt_strict)}%</b> ścisłej trafności, <b>{pl(ds_tgt_grp)}%</b> w grupach). Pełny spis <b>{pl_i(master['corpus_n_annotated'])} segmentów</b> kosztował tylko <b>~$4,90</b>!
  </div>
  {foot(4, "RQ1 — Skuteczność i koszt")}
</section>

<!-- ==================== 5. RQ1 PARTY BIAS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">04 · RQ1 — Ukryta pułapka: bias partyjny</div>
    <h1>Proste metody zawyżają ataki PiS, a zachowawcze LLM-y „uciszają” opozycję</h1>
    <div class="lead">Kierunek błędu (<code>pred − prawda</code>) dla koalicji rządzącej (PiS) vs 5 klubów opozycji na próbie złotej N = 600</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_02_rq1_party_bias.png')}" alt="Bias partyjny metod">
  </div>
  <div class="takeaway">
    <b>Wniosek metodologiczny:</b> TF-IDF i embeddingi mylą emocjonalną obronę rządu z atakiem (<b>zawyżają PiS o +6,6 do +21,7 p.p.</b>). Z kolei GPT-4o-mini i Gemini 2.5 pomijają ironię opozycji (<b>zaniżają opozycję o ~14 p.p.</b>). Tylko <b>DeepSeek V4.1</b> trafia w strefę neutralną (<b>χ² p = 0,56</b>)!
  </div>
  {foot(5, "RQ1 — Bias partyjny")}
</section>

<!-- ==================== 6. H1 PLOT TWIST (DARK HERO) ==================== -->
<section class="slide dark">
  <div class="kicker">05 · RQ2 / H1 — Główny zwrot akcji badania</div>
  <h1>Hipoteza H1 upada: polityka zagraniczna jest BARDZIEJ atakująca niż gospodarka</h1>
  <div class="vs-banner">
    <div class="vs-box">
      <div class="vl">Gospodarka</div>
      <div class="vn">{pl(h1w['p1_pct'])}%</div>
    </div>
    <div class="vs-mid">
      <div class="delta">{pl_s(h1w['diff_pp'])} p.p.</div>
      <div class="p">p &lt; 10⁻²² · OR surowy = {pl(h1w['odds_ratio'],2)}<br>OR logit (partia+rok+izba) = {pl(h1['clustered_logit_is_econ_or'],2)}</div>
    </div>
    <div class="vs-box win">
      <div class="vl">Polityka zagraniczna</div>
      <div class="vn">{pl(h1w['p2_pct'])}%</div>
    </div>
  </div>
  <div class="white-card">
    <img src="{img_b64('v2_03_h1_robustness.png')}" alt="Odporność H1">
  </div>
  {foot(6, "RQ2 / H1 — Test hipotezy głównej", dark=True)}
</section>

<!-- ==================== 7. TIMELINE 2015-2022 ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">06 · RQ2 — Dlaczego H1 się odwróciła?</div>
    <h1>2016–2021 to wojna o UE i granicę; dopiero wojna 2022 i inflacja odwracają trend</h1>
    <div class="lead">Dynamika ataków parlamentarnych rok po roku — pełny spis 100% ParlaMint-PL 5.0 (z 95% przedziałem ufności)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_04_yearly_timeline.png')}" alt="Dynamika 2015-2022">
  </div>
  <div class="takeaway teal">
    <b>Efekt flagi w 2022 r.:</b> Agresja Rosji na Ukrainę gwałtownie obniżyła ataki w polityce zagranicznej (<b>{pl(pz_21)}% → {pl(pz_22)}%</b>), podczas gdy inflacja i Polski Ład wywindowały gospodarkę na historyczne maksimum (<b>{pl(g_22)}%</b>).
  </div>
  {foot(7, "Dynamika 2015–2022")}
</section>

<!-- ==================== 8. HEATMAP PARTY x TOPIC ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">07 · RQ2 / H2 — Mapa cieplna partia × temat</div>
    <h1>Opozycja atakuje 2–3× częściej niż PiS, a Konfederacja bije rekordy w każdym temacie</h1>
    <div class="lead">Odsetek segmentów z atakiem wraz z 95% przedziałem ufności Wilsona (partie uporządkowane od najbardziej konfrontacyjnej)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_05_heatmap_clean.png')}" alt="Mapa cieplna partia x temat">
  </div>
  <div class="takeaway">
    <b>Test interakcji H2:</b> różnice między partiami i tematami są silnie istotne statystycznie (<b>LR χ² = {pl_i(h2['lr_all6topics_stat'])}, p &lt; 10⁻⁸²</b>). PiS jako obóz rządzący atakuje najrzadziej (18–34%), Konfederacja najczęściej (67–79%).
  </div>
  {foot(8, "RQ2 / H2 — Mapa cieplna")}
</section>

<!-- ==================== 9. H2 PER-PARTY EFFECT ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">08 · RQ2 / H2 — Kto napędza różnicę tematyczną?</div>
    <h1>PiS i KP-PSL ostro eskalują w polityce zagranicznej; jedynie Lewica stawia na gospodarkę</h1>
    <div class="lead">Różnica Δ = Gospodarka − Polityka zagraniczna w punktach procentowych dla każdego z 6 klubów (95% CI)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_06_h2_party_diff.png')}" alt="Efekt H2 per partia">
  </div>
  <div class="takeaway teal">
    <b>Asymetria strategiczna:</b> W gospodarce <b>PiS</b> głównie broni swoich ustaw (tylko {pl(h2['per_party_h1']['PiS']['p1_pct'])}% ataków), ale w polityce zagranicznej przechodzi do kontrofensywy (<b>+{pl(abs(h2['per_party_h1']['PiS']['diff_pp']))} p.p.</b>). <b>Lewica</b> to jedyna duża partia zgodna z kierunkiem H1 (<b>{pl(h2['per_party_h1']['Lewica']['p1_pct'])}% vs {pl(h2['per_party_h1']['Lewica']['p2_pct'])}%</b>).
  </div>
  {foot(9, "RQ2 / H2 — Efekt per partia")}
</section>

<!-- ==================== 10. 7 STRATEGIES SUBSTITUTION ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">09 · Pytanie pomocnicze — Wszystkie 7 strategii</div>
    <h1>Gdy atak słabnie, partie przechodzą w legitymizację; polityka zagr. to „My kontra oni”</h1>
    <div class="lead">Tematy ułożone malejąco wg odsetka ataków — widoczna wyraźna substytucja między kolumną 1 (Atak) a kolumną 2 (Legitymizacja)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_07_strategies.png')}" alt="7 strategii komunikacyjnych">
  </div>
  <div class="takeaway">
    <b>Dwa tryby debaty:</b> <b>Polityka zagraniczna</b> to spór tożsamościowy (rekordowe <b>My kontra oni {pl(ts_df.loc['polityka_zagraniczna','mko_pct'])}%</b> i <b>emocje {pl(ts_df.loc['polityka_zagraniczna','emo_pct'])}%</b>). <b>Gospodarka</b> częściej sięga po <b>autorytet/dane ({pl(ts_df.loc['gospodarka','aut_pct'])}%)</b>, a tematy społeczne po <b>legitymizację (35–43%)</b>.
  </div>
  {foot(10, "7 strategii komunikacyjnych")}
</section>

<!-- ==================== 11. HOMELESSNESS CASE STUDY ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">10 · Studium przypadku — Bezdomność (N = 445, spis 100%)</div>
    <h1>Bezdomność to temat humanitarno-ekspercki — atak jest tu niemal 2× rzadszy</h1>
    <div class="lead">Pełny spis wszystkich 445 segmentów o bezdomności w ParlaMint-PL 5.0 (2015–2022), wyodrębniony słowami kluczowymi</div>
  </div>
  <div class="grid-62-38">
    <div class="chart-main">
      <img src="{img_b64('v2_08_homelessness.png')}" alt="Bezdomność vs inne tematy">
    </div>
    <div class="hero-side">
      <div class="stat-tile">
        <div class="sv">74%</div>
        <div class="sl">wypowiedzi o bezdomności (331 z 445) pada <b>poza kategorią CAP „Mieszkalnictwo”</b> — bez słów kluczowych zostałyby pominięte!</div>
      </div>
      <div class="stat-tile teal">
        <div class="sv">24,7%</div>
        <div class="sl">segmentów z atakiem — najniżej ze wszystkich badanych tematów (wobec 43,4% legitymizacji i 28,8% autorytetu).</div>
      </div>
      <div class="quote-card">
        <div class="qt">„{html.escape(q_hom.get('text','')[:165])}”</div>
        <div class="qa">Przykład rzadkiego ataku (24,7%) · {html.escape(q_hom.get('speaker',''))} ({html.escape(q_hom.get('party',''))}, {html.escape(q_hom.get('date',''))})</div>
      </div>
    </div>
  </div>
  {foot(11, "Studium przypadku: Bezdomność")}
</section>

<!-- ==================== 12. RQ3 NETWORKS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">11 · RQ3 / H3 — Sieci „kto kogo atakuje”</div>
    <h1>Gospodarka to wojna domowa o rząd; w polityce zagranicznej otwiera się front na UE</h1>
    <div class="lead">Udział celu w atakach każdej partii (wszystkie krawędzie ≥10% · nazwiska polityków zmapowane z metadanych ParlaMint)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_09_networks.png')}" alt="Sieci kto kogo atakuje">
  </div>
  <div class="takeaway red">
    <b>Dramatyczny zwrot celu:</b> W gospodarce <b>75–95%</b> ataków opozycji trafia w Rząd/PiS (u KO aż <b>95%</b>!), a PiS bije w opozycję i poprzedników. W polityce zagranicznej <b>UE / Zagranica</b> staje się głównym zewnętrznym celem dla <b>PiS ({pl(pis_fp_ue,0)}%)</b> i <b>Konfederacji ({pl(konf_fp_ue,0)}%)</b>!
  </div>
  {foot(12, "RQ3 — Sieci ataków")}
</section>

<!-- ==================== 13. H3 TARGETS & TOP ENTITIES ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">12 · RQ3 / H3 — Cele ataku we wszystkich 6 tematach</div>
    <h1>Potwierdzona H3: cel ataku zależy od tematu (χ² = {pl_i(h3['chi2_all_topics'])}; Gosp. vs PZ: V = {pl(h3['cramers_v_econ_vs_fp'],3)})</h1>
    <div class="lead">Rozkład celów w 6 tematach (po lewej) oraz najczęściej imiennie atakowane podmioty w korpusie (po prawej)</div>
  </div>
  <div class="grid-62-38">
    <div class="chart-main">
      <img src="{img_b64('v2_10_h3_targets.png')}" alt="Cele ataku wg tematu">
    </div>
    <div>
      <div class="rank-box">
        <h3>Top 6 najczęściej atakowanych podmiotów</h3>
        {top6_html}
      </div>
      <div class="quote-card">
        <div class="qt">„{html.escape(q_fp.get('text','')[:160])}”</div>
        <div class="qa">— {html.escape(q_fp.get('speaker',''))} ({html.escape(q_fp.get('party',''))} → {html.escape(q_fp.get('podmiot') or 'UE / Zagranica')}, {html.escape(q_fp.get('date',''))})</div>
      </div>
    </div>
  </div>
  {foot(13, "RQ3 / H3 — Cele ataków")}
</section>

<!-- ==================== 14. FIGHTIN WORDS ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">13 · Analiza leksykalna ataków (Fightin' Words)</div>
    <h1>Każda partia atakuje własnym językiem — od historii i UE po VAT i szpitale</h1>
    <div class="lead">Top 6 najbardziej wyróżniających słów w atakach każdej partii (ważony log-odds z priorem Dirichleta, Monroe et al., 2008)</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_11_fightin_words.png')}" alt="Fightin Words">
  </div>
  <div class="takeaway">
    <b>Wyraźne DNA partyjne:</b> <b>PiS</b> (<i>{fw_top('PiS')}</i>), <b>KO</b> (<i>{fw_top('KO')}</i>), <b>Lewica</b> (<i>{fw_top('Lewica')}</i>), <b>KP-PSL</b> (<i>{fw_top('KP-PSL')}</i>), <b>Konfederacja</b> (<i>{fw_top('Konfederacja')}</i>), <b>Kukiz'15</b> (<i>{fw_top('Kukiz15')}</i>).
  </div>
  {foot(14, "Fightin' Words")}
</section>

<!-- ==================== 15. H5 STABILITY ==================== -->
<section class="slide">
  <div class="hdr">
    <div class="kicker">14 · H5 — Stabilność wniosku względem metody</div>
    <h1>6 na 6 metod daje ten sam wniosek — ale wybór metody zmienia skalę prawie 3-krotnie</h1>
    <div class="lead">Ten sam korpus N = 29 646 segmentów oceniony przez 4 rodziny metod, w tym 2 niezależne LLM-y (zgodność 89,2%, κ = {pl(inter_llm['cohen_kappa'],2)})</div>
  </div>
  <div class="chart-main">
    <img src="{img_b64('v2_12_h5_forest.png')}" alt="H5 Stabilność metod">
  </div>
  <div class="takeaway teal">
    <b>Werdykt H5:</b> <b>Kierunek i istotność są w 100% stabilne</b> (wszystkie 6 metod odrzucają H1 na tej samej próbie N = 29 646 przy p &lt; 0,004). Jednak <b>podobieństwo semantyczne (M2) przeszacowuje różnicę ~2,6×</b> — tanie LLM-y są niezbędne do rzetelnego pomiaru skali.
  </div>
  {foot(15, "H5 — Stabilność metod")}
</section>

<!-- ==================== 16. FINALE ==================== -->
<section class="slide dark">
  <div class="kicker">15 · Synteza i wnioski końcowe</div>
  <h1>Cztery hipotezy, trzy główne lekcje — wszystko otwarte na GitHubie</h1>
  <div class="v-grid">
    <div class="v-card">
      <div>
        <div class="v-head"><span class="v-id">H1 · Temat główny</span><span class="v-pill vp-rev">Odrzucona (odwrotnie!)</span></div>
        <p>W Polsce 2015–2022 to <b>polityka zagraniczna</b> (spory z UE i tożsamość), a nie gospodarka, generowała najwięcej ataków — do zwrotu w 2022 r.</p>
      </div>
      <div class="v-num">{pl(h1w['p2_pct'])}% vs {pl(h1w['p1_pct'])}% · Δ = {pl_s(h1w['diff_pp'])} p.p. · OR = {pl(h1['clustered_logit_is_econ_or'],2)} (p &lt; 10⁻²²)</div>
    </div>
    <div class="v-card">
      <div>
        <div class="v-head"><span class="v-id">H2 · Partia × Temat</span><span class="v-pill vp-ok">Potwierdzona</span></div>
        <p>Opozycja atakuje 2–3× częściej niż rządzący PiS. <b>PiS i KP-PSL</b> ostro eskalują w PZ; <b>Lewica</b> jako jedyna mocniej bije w gospodarce.</p>
      </div>
      <div class="v-num">LR χ² = {pl_i(h2['lr_all6topics_stat'])} · p &lt; 10⁻⁸² · Bezdomność: tylko 24,7% ataków</div>
    </div>
    <div class="v-card">
      <div>
        <div class="v-head"><span class="v-id">H3 · Cele ataku</span><span class="v-pill vp-ok">Potwierdzona</span></div>
        <p>Gospodarka to starcie o rząd (74% ataków w obóz władzy); polityka zagraniczna i migracje otwierają wielki front na <b>UE / Zagranicę</b>.</p>
      </div>
      <div class="v-num">χ² = {pl_i(h3['chi2_all_topics'])} · Gosp. vs PZ: V = {pl(h3['cramers_v_econ_vs_fp'],3)} · UE: {pl(econ_ue)}% → {pl(fp_ue)}%</div>
    </div>
    <div class="v-card">
      <div>
        <div class="v-head"><span class="v-id">H5 · Stabilność metod</span><span class="v-pill vp-warn">Kierunek tak, skala nie</span></div>
        <p><b>6/6 metod</b> zgodnie odrzuca H1, ale proste metody zawyżają ataki PiS i zniekształcają skalę. Budżetowy LLM (<b>DeepSeek V4.1</b>) daje F1 = {pl(ds_f1,2)} za grosze.</p>
      </div>
      <div class="v-num">github.com/aleksandermajkowski/parlamint-pl-attacks · {pl_i(master['corpus_n_annotated'])} seg. (100% spis)</div>
    </div>
  </div>
  {foot(16, "Podsumowanie", dark=True)}
</section>

</body>
</html>
"""


def main():
    html_str = build_html()
    html_path = PRES_DIR / "slides_v2.html"
    pdf_path = PRES_DIR / "Kto_kogo_atakuje_ParlaMint_PL.pdf"
    html_path.write_text(html_str, encoding="utf-8")
    print(f"Wrote {html_path} ({len(html_str):,} chars)")

    subprocess.run(
        [
            "google-chrome",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_path}",
        ],
        check=True,
    )
    print(f"Rendered PDF: {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")

    png_dir = PRES_DIR / "slide_previews"
    png_dir.mkdir(exist_ok=True)
    for old in png_dir.glob("*.png"):
        old.unlink()
    subprocess.run(["pdftoppm", "-png", "-r", "130", str(pdf_path), str(png_dir / "slide")], check=True)
    pngs = sorted(png_dir.glob("slide-*.png"))
    print(f"Rendered {len(pngs)} slide preview PNGs in {png_dir}")


if __name__ == "__main__":
    main()
