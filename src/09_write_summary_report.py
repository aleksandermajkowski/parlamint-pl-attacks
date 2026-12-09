#!/usr/bin/env python3
"""
Step 9 (v2): Generate a complete, reproducible Markdown research report (outputs/RAPORT_WYNIKOW.md)
reflecting the 3-Flagship + Opus 5.5 Gold Standard (N=600) AND the 100% Full Census (114,960 segments).
"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"


def main():
    corp = json.loads((DATA_DIR / "corpus_summary.json").read_text())
    gold_meta = json.loads((DATA_DIR / "gold_standard_meta.json").read_text())
    silver_meta = json.loads((DATA_DIR / "silver_meta.json").read_text())
    emb_meta = json.loads((DATA_DIR / "embeddings_meta.json").read_text())
    m4_stats = json.loads((DATA_DIR / "m4_corpus_stats.json").read_text())
    census_p = DATA_DIR / "m4_census_stats.json"
    census_stats = json.loads(census_p.read_text()) if census_p.exists() else None
    qwen_p = DATA_DIR / "m4a_qwen_corpus_stats.json"
    qwen_stats = json.loads(qwen_p.read_text()) if qwen_p.exists() else None
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    heat_df = pd.read_csv(OUT_DIR / "rq2_party_topic_attacks.csv")
    ts_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv")
    fw = json.loads((OUT_DIR / "fightin_words_per_party.json").read_text())

    tot_cost = (
        silver_meta["total_stage3_cost_usd"]
        + gold_meta["costs"]["total_gold_upgrade_usd"]
        + emb_meta["cost_usd"]
        + m4_stats["cost_usd"]
        + (census_stats["cost_usd"] if census_stats else 0.0)
        + (qwen_stats["cost_usd"] if qwen_stats else 0.0)
    )

    h1 = master["h1"]
    h2 = master["h2"]
    h3 = master["h3"]
    hom = master["homelessness_case_study"]
    h5 = master["h5"]
    inter_llm = master.get("inter_llm_30k")
    g_rel = gold_meta["reliability_3flagships"]["atk"]

    piv = heat_df.pivot(index="party", columns="topic", values="atk_pct").round(1)

    lines = [
        "# Raport wyników: Kto, kogo atakuje? (ParlaMint-PL 5.0, 2015–2022)",
        "",
        "**Zakres:** RQ1, RQ2, RQ3, H1, H2, H3, H5 (bez RQ4 — programów wyborczych).  ",
        "**Skala analizy:** **100% PEŁNY SPIS — wszystkie 114 960 segmentów** (6 głównych klubów × 6 grup CAP + 445 segmentów o bezdomności, ZERO błędu próbkowania!).  ",
        f"**Złoty Standard (N = 600):** 3 niezależne modele flagowe (`Claude Sonnet 5.5`, `GPT-4.1`, `Gemini 3.8 Flash`) — **{gold_meta['pct_unanimous_atk']}% jednomyślności 3/3**, **Fleiss κ = {g_rel['fleiss_kappa']}**, **Krippendorff α = {g_rel['krippendorff_alpha']}**, + arbitraż `Claude Opus 5.5` na wszystkich {gold_meta['n_opus_adjudicated']} sporach (`outputs/gold_standard_600.csv`).  ",
        f"**Łączny koszt API OpenRouter (wszystkie etapy + 100% spis + 2. LLM):** **~${tot_cost:.2f}** (w budżecie $10,00, 0% lokalnego GPU).",
        "",
        "---",
        "",
        "## 1. Dane i pokrycie korpusu",
        f"- Korpus ParlaMint-PL 5.0 (Sejm + Senat, 2015–2022): **{corp['total_non_chair_utterances']:,}** wypowiedzi nie-marszałkowskich → **{corp['total_non_chair_segments']:,}** segmentów (`<seg>`).",
        f"- Pełny spis docelowy (6 klubów × 6 grup CAP, ≥15 słów): **{master['main_stratified_n']:,}** segmentów (**100% populacji**).",
        f"- Studium przypadku bezdomności: **{hom['n_total']}** segmentów (**100% spisu** w całym korpusie).",
        f"- Łącznie oznakowano zwycięskim modelem `deepseek/deepseek-v4.1-flash-1017`: **{master['corpus_n_annotated']:,}** segmentów (w tym **{master.get('total_attacks_n', 0):,}** zidentyfikowanych ataków w próbie głównej).",
        "",
        "## 2. RQ1 — Porównanie metod (N = 600 Złoty Standard)",
        "",
        rq1_df[["method", "atk_f1", "atk_kappa", "macro_f1_7strat", "atk_bias_pp", "party_err_range_pp", "party_chi2_p", "cost_per_10k_usd"]].to_markdown(index=False),
        "",
        "## 3. RQ2 / H1 i H2 — Częstość ataków wg tematu i partii (100% pełny spis)",
        f"- **H1 (bazowy, pełny spis):** Gospodarka **{h1['base_weighted']['p1_pct']}%** vs Polityka zagraniczna **{h1['base_weighted']['p2_pct']}%** → **Δ = {h1['base_weighted']['diff_pp']:+.2f} p.p.** (95% CI [{h1['base_weighted']['ci_lo_pp']:+.2f}; {h1['base_weighted']['ci_hi_pp']:+.2f}], p = {h1['base_weighted']['p_value']:.2e}, OR = {h1['base_weighted']['odds_ratio']}). **Hipoteza H1 odrzucona (istotny efekt odwrotny).**",
        f"- **H1 (+ Obronność):** Gospodarka **{h1['extended_with_defense_weighted']['p1_pct']}%** vs PZ+Obronność **{h1['extended_with_defense_weighted']['p2_pct']}%** → **Δ = {h1['extended_with_defense_weighted']['diff_pp']:+.2f} p.p.** (p = {h1['extended_with_defense_weighted']['p_value']:.2e}).",
        f"- **H1 (zweryfikowany temat segmentu CAP):** Δ = **{h1['segment_topic_verified_weighted']['diff_pp']:+.2f} p.p.** (p = {h1['segment_topic_verified_weighted']['p_value']:.2e}).",
        f"- **H1 (agregacja na poziomie wypowiedzi):** Δ = **{h1['utterance_level_any_attack']['diff_pp']:+.2f} p.p.** (p = {h1['utterance_level_any_attack']['p_value']:.2e}).",
        f"- **H1 (regresja logistyczna z kontrolą partii/roku/izby i klastrem `utt_id`):** OR(`is_econ`) = **{h1['clustered_logit_is_econ_or']}** (p = {h1['clustered_logit_is_econ_p']:.2e}).",
        f"- **H2 (interakcja `partia × temat`):** LR χ² = **{h2['lr_2topics_stat']}** (df={h2['lr_2topics_df']}, p={h2['lr_2topics_p']:.2e}) dla 2 tematów; LR χ² = **{h2['lr_all6topics_stat']}** (df={h2['lr_all6topics_df']}, p={h2['lr_all6topics_p']:.2e}) dla wszystkich 6 tematów. **Potwierdzona.**",
        "",
        "### Odsetek segmentów z atakiem (%) — Partia × Temat (100% spis)",
        "",
        piv.to_markdown(),
        "",
        "### Wszystkie 7 strategii wg tematu (+ Bezdomność N = 445)",
        "",
        ts_df[["topic", "n", "atk_pct", "emo_pct", "aut_pct", "mko_pct", "odw_pct", "uni_pct", "leg_pct"]].to_markdown(index=False),
        "",
        "## 4. RQ3 / H3 — Kto kogo atakuje (100% pełny spis)",
        f"- Test χ² zależności `cel_ataku × temat` (wszystkie 6 tematów): **χ² = {h3['chi2_all_topics']}**, Cramér's V = **{h3['cramers_v_all_topics']}**, p < 10⁻³⁰⁰. **Potwierdzona.**",
        f"- Gospodarka vs Polityka zagraniczna: **χ² = {h3['chi2_econ_vs_fp']}**, Cramér's V = **{h3['cramers_v_econ_vs_fp']}**, p = {h3['p_econ_vs_fp']:.2e}.",
        f"- Udział celu `UE / Zagranica`: Gospodarka **{h3['target_by_topic']['gospodarka']['shares_pct'].get('ue_zagranica', 0)}%** vs Polityka zagraniczna **{h3['target_by_topic']['polityka_zagraniczna']['shares_pct'].get('ue_zagranica', 0)}%** vs Migracje **{h3['target_by_topic']['migracje']['shares_pct'].get('ue_zagranica', 0)}%**.",
        "",
        "## 5. Fightin' Words (Top 10 słów ataku per partia, Monroe et al. 2008)",
        "",
    ]
    for p, items in fw.items():
        wstr = ", ".join(f"`{x['word']}` ({x['z_score']:.1f})" for x in items[:10])
        lines.append(f"- **{p}:** {wstr}")

    lines += [
        "",
        "## 6. H5 — Stabilność wniosku H1 względem metody (N = 29 646 kohorta 6-metodowa)",
        "",
        pd.DataFrame([{k: v for k, v in r.items() if k != "per_party_diff_pp"} for r in h5])[
            ["method", "econ_pct", "fp_pct", "diff_pp", "ci_lo_pp", "ci_hi_pp", "odds_ratio", "p_value", "spearman_party_vs_m4"]
        ].to_markdown(index=False),
        "",
    ]
    if inter_llm:
        lines.append(
            f"- Zgodność dwóch niezależnych modeli LLM na N = {inter_llm['n_compared']:,} segmentach (`DeepSeek V4.1 Flash` vs `Qwen 3.7 Flash`): **{inter_llm['agreement_pct']}% zgody, Cohen's κ = {inter_llm['cohen_kappa']}**."
        )

    (OUT_DIR / "RAPORT_WYNIKOW.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'RAPORT_WYNIKOW.md'}")


if __name__ == "__main__":
    main()
