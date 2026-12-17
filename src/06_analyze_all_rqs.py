#!/usr/bin/env python3
"""
Step 6: Complete statistical analysis for RQ2 (H1, H2, auxiliary strategies, homelessness case study),
RQ3 (H3, politician->party mapping from ParlaMint metadata, directed attack matrices),
Result #5 (Fightin' Words — Monroe, Colaresi & Quinn 2008 informative Dirichlet log-odds),
and H5 / Result #6 (stability of H1 effect across M1, M2, M3, M4 on all 29,646 stratified segments).
"""
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency, norm

from openrouter_utils import STRAT_KEYS

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

MAJOR_PARTIES = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]
TOPIC_ORDER = [
    "gospodarka",
    "zdrowie",
    "mieszkalnictwo",
    "migracje",
    "polityka_zagraniczna",
    "obronnosc",
]

POLISH_STOPWORDS = set(
    """
    a aby ach acz aczkolwiek aj albo ale ależ ani aż bardziej bardzo bo bowiem by byli bynajmniej być był była było były będę będzie
    będą będące będziecie będziemy będziesz ci ciebie cię co cokolwiek coś czasami czasem czemu czy czyli daleko dla dlaczego dlatego do
    dobrze dokąd dość dużo dwa dwaj dwie dwoje dziś dzisiaj gdy gdyby gdyż gdzie gdziekolwiek gdzieś go i ich ile im inna inne inny innych
    iż ja jak jakaś jakby jaki jakichś jakie jakiś jakiż jakkolwiek jako jakoś je jeden jedna jedno jednak jednakże jednego jednej jednym
    jednych jego jej jemu jeśli jest jestem jeszcze jeżeli już ją każdy kiedy kilka kimś kto ktokolwiek ktoś która które którego której
    który których którym którzy ku lat lecz lub ma mają mało mam mi mimo między mną mnie mogą moi moim moja moje może możliwe można mój
    mu musi my na nad nam nami nas nasi nasz nasza nasze naszego naszej naszych natomiast natychmiast nawet nią nic nich nie niech niego
    niej niemu nigdy nim nimi niż no o obok od około on ona one oni ono oraz oto owszem pan pana pani panie panowie panów państwa państwo
    panu po pod podczas pomimo ponad ponieważ powinien powinna powinni powinno poza prawie przecież przed przede przedtem przez przy
    raz również sam sama są się skąd skądinąd sobie sobą sposób swoje ta tak taka taki takie także tam te tego tej temu ten teraz też to
    tobą tobie toteż trzeba tu tutaj twoi twoim twoja twoje twój ty tych tylko tym u w wam wami was wasz wasza wasze we według wiele wielu
    więc więcej wszyscy wszystkich wszystkie wszystkim wszystko wtedy wy właśnie wobec wokół z za zapewne zawsze ze zł zwłaszcza żaden żadna
    żadne żadnych że żeby pana pani panie marszałku wysoka izbo szanowni państwo szanowny panie wysoki sejmie wysoki senacie dziękuję
    bardzo proszę bardzo panie premierze panie ministrze pani minister proszę państwa chciałbym chciałabym chcę mówić powiedzieć powiem
    pytanie odpowiedź ustawa ustawy ustawę projektu projekt komisja komisji głosowanie poprawka poprawki artykuł artykułu ustęp pkt
    roku roku lat lata rok dni dzień dzisiaj dziś wczoraj jutro tutaj tam właśnie oczywiście dokładnie niestety naprawdę proszę
    polsce polski polska polskie polskich polskim polską polsku kraju kraj rząd rządu rządem rządy posłowie poseł posła senator
    chciałam chciałem chcemy mówię mówią mówiłem mówiłam drodzy prostu klub klubu klubie koła koło dzwonek oklaski głosy sali
    imieniu wnoszę zgłaszam szanowny szanowna koleżanki koledzy parlamentarny poselski poselskiego parlamentarnego
    powiedział powiedziała zapytać robicie robią robimy czcigodny czcigodna tys projektem projektu zmiany zmian bydgoszczy mówi mówił mówiła
    """.split()
)

# Self-identification tokens to exclude per party (prevents "W imieniu klubu X..." dominating Fightin' Words)
PARTY_SELF_STOP = {
    "PiS": {"pis", "prawa", "sprawiedliwości", "sprawiedliwość", "prawo"},
    "KO": {"koalicji", "koalicja", "obywatelskiej", "obywatelska", "platformy", "platforma"},
    "KP-PSL": {"psl", "ludowe", "ludowego", "stronnictwo", "stronnictwa", "koalicja", "koalicji"},
    "Lewica": {"lewica", "lewicy", "lewicę", "lewicą", "sojusz", "razem"},
    "Konfederacja": {"konfederacja", "konfederacji", "konfederację", "konfederacją"},
    "Kukiz15": {"kukiz", "kukiza", "kukiz15"},
}


def wilson_ci(k: float, n: float, z: float = 1.959963984540054):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def weighted_prop_ci(y: np.ndarray, w: np.ndarray, z: float = 1.959963984540054):
    """Horvitz-Thompson weighted proportion + Kish effective sample size Wilson/Wald CI."""
    w = np.asarray(w, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) == 0 or w.sum() <= 0:
        return 0.0, 0.0, 0.0, 0.0
    p = float(np.sum(w * y) / np.sum(w))
    # Kish effective sample size n_eff = (sum w)^2 / sum(w^2)
    n_eff = float((w.sum() ** 2) / np.sum(w**2))
    _, lo, hi = wilson_ci(p * n_eff, n_eff, z=z)
    return p, lo, hi, n_eff


def diff_two_props_ci(y1, w1, y2, w2):
    p1, _, _, n1 = weighted_prop_ci(y1, w1)
    p2, _, _, n2 = weighted_prop_ci(y2, w2)
    diff = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / max(n1, 1) + p2 * (1 - p2) / max(n2, 1))
    z_stat = diff / max(se, 1e-12)
    pval = float(2 * (1 - norm.cdf(abs(z_stat))))
    ci_lo = diff - 1.959964 * se
    ci_hi = diff + 1.959964 * se
    # Odds ratio
    p1c = np.clip(p1, 1e-5, 1 - 1e-5)
    p2c = np.clip(p2, 1e-5, 1 - 1e-5)
    or_val = (p1c / (1 - p1c)) / (p2c / (1 - p2c))
    return {
        "p1_pct": round(p1 * 100, 2),
        "p2_pct": round(p2 * 100, 2),
        "diff_pp": round(diff * 100, 2),
        "ci_lo_pp": round(ci_lo * 100, 2),
        "ci_hi_pp": round(ci_hi * 100, 2),
        "z_stat": round(float(z_stat), 2),
        "p_value": pval,
        "odds_ratio": round(float(or_val), 3),
        "n1_eff": round(n1, 1),
        "n2_eff": round(n2, 1),
    }


def build_politician_party_mapper(speakers_df: pd.DataFrame):
    """Map surname / full name mentions in `podmiot` to party using ParlaMint-PL metadata + major leaders."""
    # Unambiguous surnames in ParlaMint-PL
    sp = speakers_df.copy()
    sp["party_clean"] = sp["primary_party"].replace("", "Rząd_PiS")
    # Build surname -> party only when unique across parties
    sur_parties = {}
    for _, row in sp.iterrows():
        s = str(row["surname"]).strip().lower()
        f = str(row["forename"]).strip().lower()
        p = str(row["primary_party"]).strip()
        if not p and row["ever_gov_member"]:
            p = "PiS"
        if not p or len(s) < 3:
            continue
        sur_parties.setdefault(s, set()).add(p)
        if f:
            sur_parties[f"{f} {s}"] = {p}

    # Explicit overrides for key national figures (including non-MPs like President, PM, EU leaders)
    manual = {
        "kaczyński": "partia_pis",
        "kaczyńskiego": "partia_pis",
        "morawiecki": "rzad_obecny",
        "morawieckiego": "rzad_obecny",
        "szydło": "rzad_obecny",
        "ziobro": "partia_pis",
        "ziobry": "partia_pis",
        "sasin": "rzad_obecny",
        "sasina": "rzad_obecny",
        "błaszczak": "rzad_obecny",
        "czarnek": "rzad_obecny",
        "niedzielski": "rzad_obecny",
        "szumowski": "rzad_obecny",
        "glapiński": "inne",
        "duda": "partia_pis",
        "tusk": "partia_ko",
        "tuska": "partia_ko",
        "schetyna": "partia_ko",
        "budka": "partia_ko",
        "trzaskowski": "partia_ko",
        "kopacz": "partia_ko",
        "rostowski": "partia_ko",
        "balcerowicz": "inne",
        "petru": "partia_ko",
        "kosiniak": "partia_psl",
        "sawicki": "partia_psl",
        "czarzasty": "partia_lewica",
        "biedroń": "partia_lewica",
        "zandberg": "partia_lewica",
        "korwin": "partia_konfederacja",
        "bosak": "partia_konfederacja",
        "braun": "partia_konfederacja",
        "mentzen": "partia_konfederacja",
        "winnicki": "partia_konfederacja",
        "kukiz": "partia_kukiz15",
        "timmermans": "ue_zagranica",
        "von der leyen": "ue_zagranica",
        "merkel": "ue_zagranica",
        "putin": "ue_zagranica",
        "komisja europejska": "ue_zagranica",
        "tsue": "ue_zagranica",
        "bruksel": "ue_zagranica",
        "unia europejska": "ue_zagranica",
    }

    party_to_target = {
        "PiS": "partia_pis",
        "KO": "partia_ko",
        "Lewica": "partia_lewica",
        "KP-PSL": "partia_psl",
        "Konfederacja": "partia_konfederacja",
        "Kukiz15": "partia_kukiz15",
    }

    def map_target(cel: str, podmiot: str) -> tuple[str, str]:
        """Returns (refined_target, mapping_source)."""
        pod_l = str(podmiot or "").strip().lower()
        # Only refine if cel is 'inne' or empty, or if podmiot clearly identifies a specific party when cel=='opozycja_ogolnie'
        if pod_l:
            for kw, mapped in manual.items():
                if kw in pod_l:
                    if cel in ("inne", "brak", ""):
                        return mapped, "manual_politician"
                    # If cel is opozycja_ogolnie but specific party leader named:
                    if cel == "opozycja_ogolnie" and mapped.startswith("partia_"):
                        return mapped, "manual_politician"
            if cel in ("inne", "brak", ""):
                # Try ParlaMint speakers dictionary
                if pod_l in sur_parties and len(sur_parties[pod_l]) == 1:
                    p = next(iter(sur_parties[pod_l]))
                    if p in party_to_target:
                        return party_to_target[p], "parlamint_listPerson"
                for tok in re.findall(r"[a-ząćęłńóśźż]{4,}", pod_l):
                    if tok in sur_parties and len(sur_parties[tok]) == 1:
                        p = next(iter(sur_parties[tok]))
                        if p in party_to_target:
                            return party_to_target[p], "parlamint_listPerson"
        return cel, "llm_direct"

    return map_target


def fightin_words(df_atk: pd.DataFrame, group_col: str = "party_major", top_k: int = 18):
    """
    Canonical Fightin' Words (Monroe, Colaresi & Quinn 2008, Political Analysis):
    Weighted log-odds ratio with informative Dirichlet prior estimated from the full attack corpus.
    """
    token_re = re.compile(r"[a-ząćęłńóśźż]{3,}", re.IGNORECASE)

    def tokenize(text: str):
        toks = token_re.findall(str(text).lower())
        return [t for t in toks if t not in POLISH_STOPWORDS and not t.isdigit()]

    # Background counts (informative prior alpha_w proportional to full attack corpus)
    counts_by_group = {}
    total_counts = Counter()
    for grp, sub in df_atk.groupby(group_col):
        c = Counter()
        for txt in sub["text"]:
            c.update(tokenize(txt))
        counts_by_group[grp] = c
        total_counts.update(c)

    # Keep vocab with >= 15 total occurrences
    vocab = [w for w, cnt in total_counts.items() if cnt >= 15]
    alpha_scale = 0.05  # informative prior strength
    alpha = {w: total_counts[w] * alpha_scale for w in vocab}
    alpha_0 = sum(alpha.values())

    results = {}
    for grp in MAJOR_PARTIES:
        if grp not in counts_by_group:
            continue
        c_i = counts_by_group[grp]
        c_j = total_counts - c_i
        n_i = sum(c_i[w] for w in vocab)
        n_j = sum(c_j[w] for w in vocab)
        if n_i == 0 or n_j == 0:
            continue

        scored = []
        self_stop = PARTY_SELF_STOP.get(grp, set())
        for w in vocab:
            if w in self_stop:
                continue
            yi = c_i[w]
            yj = c_j[w]
            if yi < 8:
                continue
            aw = alpha[w]
            # Log-odds
            num_i = yi + aw
            den_i = (n_i + alpha_0) - num_i
            num_j = yj + aw
            den_j = (n_j + alpha_0) - num_j
            delta = np.log(num_i / max(den_i, 1e-9)) - np.log(num_j / max(den_j, 1e-9))
            var = 1.0 / num_i + 1.0 / num_j
            z = float(delta / np.sqrt(var))
            scored.append({"word": w, "z_score": round(z, 2), "log_odds": round(float(delta), 3), "count_party": int(yi), "count_other": int(yj)})

        scored.sort(key=lambda x: x["z_score"], reverse=True)
        results[grp] = scored[:top_k]
    return results


def main():
    census_p = DATA_DIR / "corpus_full_census.parquet"
    census_m4_p = DATA_DIR / "preds_m4_census.parquet"
    is_full_census = census_p.exists() and census_m4_p.exists()

    working_h5 = pd.read_parquet(DATA_DIR / "corpus_working.parquet")
    working_h5["year"] = working_h5["date"].astype(str).str[:4].astype(int)
    m1 = pd.read_parquet(DATA_DIR / "preds_m1_working.parquet")
    m2 = pd.read_parquet(DATA_DIR / "preds_m2_working.parquet")
    m3 = pd.read_parquet(DATA_DIR / "preds_m3_working.parquet")
    speakers = pd.read_parquet(DATA_DIR / "speakers.parquet")

    if is_full_census:
        working = pd.read_parquet(census_p)
        m4 = pd.read_parquet(census_m4_p)
        print(f"Using 100% FULL CENSUS mode: {len(working):,} segments!")
    else:
        working = working_h5.copy()
        m4 = pd.read_parquet(DATA_DIR / "preds_m4_working.parquet")

    # Merge M4 onto working/census
    df = working.merge(m4, on="seg_id", how="inner")
    df["year"] = df["date"].astype(str).str[:4].astype(int)
    print(f"Merged corpus + M4: {len(df):,} / {len(working):,} segments")

    # Refine attack target using ParlaMint speaker metadata
    mapper = build_politician_party_mapper(speakers)
    refined_cels, map_srcs = [], []
    for atk, cel, pod in zip(df["atk"], df["cel"], df["podmiot"]):
        if int(atk) == 0:
            refined_cels.append("brak")
            map_srcs.append("none")
        else:
            rc, ms = mapper(cel, pod)
            refined_cels.append(rc)
            map_srcs.append(ms)
    df["cel_refined"] = refined_cels
    df["cel_map_source"] = map_srcs

    # Collapse target into clean analytical categories for RQ3 networks & tables
    # Note: merge rzad_obecny + partia_pis option AND keep separate!
    TARGET_LABELS = {
        "rzad_obecny": "Rząd obecny (PiS)",
        "partia_pis": "PiS (partia)",
        "partia_ko": "KO / PO",
        "partia_lewica": "Lewica",
        "partia_psl": "KP-PSL",
        "partia_konfederacja": "Konfederacja",
        "partia_kukiz15": "Kukiz'15",
        "poprzednie_rzady": "Poprzednie rządy",
        "opozycja_ogolnie": "Opozycja ogólnie",
        "ue_zagranica": "UE / Zagranica",
        "inne": "Inne instytucje",
    }
    df["cel_label"] = df["cel_refined"].map(TARGET_LABELS).fillna("Brak")

    # Save master annotated dataset (Deliverable #7!)
    df.to_parquet(DATA_DIR / "corpus_annotated_m4.parquet", index=False)
    # Also save compact reusable CSV for sharing
    export_cols = [
        "seg_id", "utt_id", "date", "year", "body", "party_major", "status_resolved",
        "speaker_name", "topic_group", "topic_en", "temat", "in_homeless_case_study",
        "n_words", "pop_weight", *STRAT_KEYS, "cel", "cel_refined", "podmiot",
    ]
    df[export_cols].to_csv(OUT_DIR / "parlamint_pl_annotated_dataset.csv.gz", index=False, compression="gzip")

    # Main stratified subset (6 major parties x 6 CAP topic groups)
    main_df = df[df["sample_source"] == "stratified_main"].copy()

    # ================================================================
    # RQ2 / H1: Gospodarka vs Polityka zagraniczna (+ extended + robustness)
    # ================================================================
    econ = main_df[main_df["topic_group"] == "gospodarka"]
    fp = main_df[main_df["topic_group"] == "polityka_zagraniczna"]
    fp_ext = main_df[main_df["topic_group"].isin(["polityka_zagraniczna", "obronnosc"])]

    h1_base_weighted = diff_two_props_ci(econ["atk"], econ["pop_weight"], fp["atk"], fp["pop_weight"])
    h1_base_unweighted = diff_two_props_ci(econ["atk"], np.ones(len(econ)), fp["atk"], np.ones(len(fp)))
    h1_ext_weighted = diff_two_props_ci(econ["atk"], econ["pop_weight"], fp_ext["atk"], fp_ext["pop_weight"])

    # Segment-level topic verified robustness check (LLM confirms segment matches utterance topic)
    econ_seg = main_df[(main_df["topic_group"] == "gospodarka") & (main_df["temat"] == "gospodarka")]
    fp_seg = main_df[(main_df["topic_group"] == "polityka_zagraniczna") & (main_df["temat"] == "polityka_zagraniczna")]
    h1_seg_verified = diff_two_props_ci(econ_seg["atk"], econ_seg["pop_weight"], fp_seg["atk"], fp_seg["pop_weight"])

    # Utterance-level aggregation robustness check (any attack segment in utterance)
    utt_agg = (
        main_df[main_df["topic_group"].isin(["gospodarka", "polityka_zagraniczna"])]
        .groupby(["utt_id", "topic_group", "party_major"], as_index=False)
        .agg(atk_any=("atk", "max"), atk_share=("atk", "mean"), w=("pop_weight", "mean"))
    )
    ue = utt_agg[utt_agg["topic_group"] == "gospodarka"]
    uf = utt_agg[utt_agg["topic_group"] == "polityka_zagraniczna"]
    h1_utt_level = diff_two_props_ci(ue["atk_any"], ue["w"], uf["atk_any"], uf["w"])

    # Segment-vs-Utterance CAP topic match rate
    topic_match_rate = {}
    for tg in TOPIC_ORDER:
        sub_t = main_df[main_df["topic_group"] == tg]
        topic_match_rate[tg] = round(float((sub_t["temat"] == tg).mean() * 100), 1)

    # Clustered logistic regression for H1 & H2 (clustered SEs by utt_id)
    reg_df = main_df[main_df["topic_group"].isin(["gospodarka", "polityka_zagraniczna"])].dropna(subset=["atk", "party_major", "year", "body", "utt_id"]).reset_index(drop=True).copy()
    reg_df["is_econ"] = (reg_df["topic_group"] == "gospodarka").astype(int)
    utt_codes = pd.Categorical(reg_df["utt_id"]).codes
    m_h1 = smf.logit("atk ~ is_econ + C(party_major) + C(year) + C(body)", data=reg_df).fit(
        cov_type="cluster", cov_kwds={"groups": utt_codes}, disp=False
    )
    m_h2 = smf.logit("atk ~ is_econ * C(party_major) + C(year) + C(body)", data=reg_df).fit(
        cov_type="cluster", cov_kwds={"groups": utt_codes}, disp=False
    )
    # Likelihood Ratio Test for H2 interaction (all 6 topics x 6 parties as well as econ vs fp)
    m_all_add = smf.logit("atk ~ C(topic_group) + C(party_major) + C(year) + C(body)", data=main_df).fit(disp=False)
    m_all_int = smf.logit("atk ~ C(topic_group) * C(party_major) + C(year) + C(body)", data=main_df).fit(disp=False)
    lr_h2_2topics = float(2 * (m_h2.llf - m_h1.llf))
    df_h2_2topics = int(m_h2.df_model - m_h1.df_model)
    from scipy.stats import chi2 as chi2_dist
    p_h2_2topics = float(chi2_dist.sf(lr_h2_2topics, df_h2_2topics))

    lr_h2_all = float(2 * (m_all_int.llf - m_all_add.llf))
    df_h2_all = int(m_all_int.df_model - m_all_add.df_model)
    p_h2_all = float(chi2_dist.sf(lr_h2_all, df_h2_all))

    # ================================================================
    # RQ2 Heatmap Matrix: Party x Topic attack rates + 95% Wilson CI
    # ================================================================
    heat_rows = []
    for party in MAJOR_PARTIES:
        for topic in TOPIC_ORDER:
            sub = main_df[(main_df["party_major"] == party) & (main_df["topic_group"] == topic)]
            p, lo, hi = wilson_ci(sub["atk"].sum(), len(sub))
            heat_rows.append(
                {
                    "party": party,
                    "topic": topic,
                    "n": int(len(sub)),
                    "pop_N": int(sub["pop_N_cell"].iloc[0]) if len(sub) else 0,
                    "atk_n": int(sub["atk"].sum()),
                    "atk_pct": round(p * 100, 2),
                    "ci_lo": round(lo * 100, 2),
                    "ci_hi": round(hi * 100, 2),
                }
            )
    heat_df = pd.DataFrame(heat_rows)
    heat_df.to_csv(OUT_DIR / "rq2_party_topic_attacks.csv", index=False)

    # Per-party H1 effect (Gospodarka - Polityka zagraniczna)
    per_party_h1 = {}
    for party in MAJOR_PARTIES:
        pe = main_df[(main_df["party_major"] == party) & (main_df["topic_group"] == "gospodarka")]
        pf = main_df[(main_df["party_major"] == party) & (main_df["topic_group"] == "polityka_zagraniczna")]
        per_party_h1[party] = diff_two_props_ci(pe["atk"], np.ones(len(pe)), pf["atk"], np.ones(len(pf)))

    # Overall topic attack rates (weighted population estimates) + all 7 strategies by topic
    topic_strats = []
    for topic in TOPIC_ORDER:
        sub = main_df[main_df["topic_group"] == topic]
        row = {"topic": topic, "n": int(len(sub)), "pop_N": int(sub["pop_weight"].sum())}
        for k in STRAT_KEYS:
            p, lo, hi, _ = weighted_prop_ci(sub[k], sub["pop_weight"])
            row[f"{k}_pct"] = round(p * 100, 2)
            row[f"{k}_lo"] = round(lo * 100, 2)
            row[f"{k}_hi"] = round(hi * 100, 2)
        topic_strats.append(row)

    # Add Homelessness case study row!
    hom = df[df["in_homeless_case_study"]].copy()
    hom_row = {"topic": "bezdomnosc", "n": int(len(hom)), "pop_N": int(len(hom))}
    for k in STRAT_KEYS:
        p, lo, hi = wilson_ci(hom[k].sum(), len(hom))
        hom_row[f"{k}_pct"] = round(p * 100, 2)
        hom_row[f"{k}_lo"] = round(lo * 100, 2)
        hom_row[f"{k}_hi"] = round(hi * 100, 2)
    topic_strats.append(hom_row)
    topic_strats_df = pd.DataFrame(topic_strats)
    topic_strats_df.to_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv", index=False)

    # Party-level overall strategies & coalition vs opposition
    party_overall = []
    for party in MAJOR_PARTIES:
        sub = main_df[main_df["party_major"] == party]
        row = {"party": party, "n": int(len(sub))}
        for k in STRAT_KEYS:
            p, lo, hi, _ = weighted_prop_ci(sub[k], sub["pop_weight"])
            row[f"{k}_pct"] = round(p * 100, 2)
            row[f"{k}_lo"] = round(lo * 100, 2)
            row[f"{k}_hi"] = round(hi * 100, 2)
        party_overall.append(row)
    pd.DataFrame(party_overall).to_csv(OUT_DIR / "rq2_strategies_by_party.csv", index=False)

    # Homelessness detailed case study breakdown
    hom_by_party = []
    for party in MAJOR_PARTIES + ["Inni"]:
        sub = hom[hom["party_major"] == party]
        if len(sub) > 0:
            p, lo, hi = wilson_ci(sub["atk"].sum(), len(sub))
            hom_by_party.append({"party": party, "n": int(len(sub)), "atk_n": int(sub["atk"].sum()), "atk_pct": round(p * 100, 1)})
    hom_targets = hom[hom["atk"] == 1]["cel_refined"].value_counts().to_dict()

    # ================================================================
    # RQ3 / H3: Who attacks whom & does target distribution depend on topic?
    # ================================================================
    atk_main = main_df[main_df["atk"] == 1].copy()
    # Clean target grouping for H3 contingency test
    ct_h3 = pd.crosstab(atk_main["topic_group"], atk_main["cel_refined"])
    chi2_h3, p_h3, dof_h3, _ = chi2_contingency(ct_h3)
    n_h3 = ct_h3.values.sum()
    cramers_v_h3 = float(np.sqrt(chi2_h3 / (n_h3 * (min(ct_h3.shape) - 1))))

    # Specific Economy vs Foreign Policy target distribution test
    atk_ef = atk_main[atk_main["topic_group"].isin(["gospodarka", "polityka_zagraniczna"])]
    ct_ef = pd.crosstab(atk_ef["topic_group"], atk_ef["cel_refined"])
    chi2_ef, p_ef, dof_ef, _ = chi2_contingency(ct_ef)
    cramers_v_ef = float(np.sqrt(chi2_ef / (ct_ef.values.sum() * (min(ct_ef.shape) - 1))))

    # Weighted target shares by topic
    target_by_topic = {}
    for tg in TOPIC_ORDER:
        sub = atk_main[atk_main["topic_group"] == tg]
        w_tot = sub["pop_weight"].sum()
        shares = (sub.groupby("cel_refined")["pop_weight"].sum() / max(w_tot, 1e-9) * 100).round(2).to_dict()
        target_by_topic[tg] = {"n_attacks": int(len(sub)), "shares_pct": shares}

    # Directed edge tables "kto kogo atakuje" for Economy, Foreign Policy, and All
    def build_directed_edges(sub_atk: pd.DataFrame) -> pd.DataFrame:
        # Map target into unified network nodes
        node_map = {
            "rzad_obecny": "Rząd / PiS",
            "partia_pis": "Rząd / PiS",
            "partia_ko": "KO / PO",
            "partia_lewica": "Lewica",
            "partia_psl": "KP-PSL",
            "partia_konfederacja": "Konfederacja",
            "partia_kukiz15": "Kukiz'15",
            "poprzednie_rzady": "Poprzednie rządy",
            "opozycja_ogolnie": "Opozycja ogólnie",
            "ue_zagranica": "UE / Zagranica",
            "inne": "Inne",
        }
        src_map = {
            "PiS": "Rząd / PiS",
            "KO": "KO / PO",
            "Lewica": "Lewica",
            "KP-PSL": "KP-PSL",
            "Konfederacja": "Konfederacja",
            "Kukiz15": "Kukiz'15",
        }
        tmp = sub_atk.copy()
        tmp["source"] = tmp["party_major"].map(src_map)
        tmp["target"] = tmp["cel_refined"].map(node_map).fillna("Inne")
        # Share of each source party's attacks going to each target (weighted)
        agg = tmp.groupby(["source", "target"], as_index=False).agg(
            n_attacks=("atk", "count"),
            weighted_attacks=("pop_weight", "sum"),
        )
        src_tot = agg.groupby("source")["weighted_attacks"].transform("sum")
        agg["share_of_source_pct"] = (agg["weighted_attacks"] / src_tot * 100).round(2)
        return agg.sort_values(["source", "share_of_source_pct"], ascending=[True, False])

    edges_econ = build_directed_edges(atk_main[atk_main["topic_group"] == "gospodarka"])
    edges_fp = build_directed_edges(atk_main[atk_main["topic_group"] == "polityka_zagraniczna"])
    edges_all = build_directed_edges(atk_main)
    edges_econ.to_csv(OUT_DIR / "rq3_edges_gospodarka.csv", index=False)
    edges_fp.to_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv", index=False)
    edges_all.to_csv(OUT_DIR / "rq3_edges_all.csv", index=False)

    # Top named entities / politicians targeted (canonicalized to avoid duplicates like "Morawiecki" vs "Mateusz Morawiecki")
    def canon_entity(e: str) -> str:
        s = str(e or "").strip()
        sl = s.lower()
        if not s or len(s) < 2:
            return ""
        rules = [
            (["morawieck"], "Mateusz Morawiecki"),
            (["kaczyńsk", "kaczynsk"], "Jarosław Kaczyński"),
            (["macierewicz"], "Antoni Macierewicz"),
            (["tusk"], "Donald Tusk"),
            (["szydło", "szydlo"], "Beata Szydło"),
            (["duda", "dudy", "dudzie"], "Andrzej Duda"),
            (["waszczykowsk"], "Witold Waszczykowski"),
            (["ziobro", "ziobry"], "Zbigniew Ziobro"),
            (["niedzielsk"], "Adam Niedzielski"),
            (["szumowsk"], "Łukasz Szumowski"),
            (["błaszczak", "blaszczak"], "Mariusz Błaszczak"),
            (["sasin"], "Jacek Sasin"),
            (["radziwiłł", "radziwill"], "Konstanty Radziwiłł"),
            (["czaputowicz"], "Jacek Czaputowicz"),
            (["glapińsk", "glapinsk"], "Adam Glapiński"),
            (["prawo i sprawiedliwość", "pis"], "PiS (partia)"),
            (["platforma obywatelska", "koalicja obywatelska"], "PO / KO"),
            (["komisja europejska", "ke"], "Komisja Europejska"),
            (["unia europejska", "ue", "bruksel", "parlament europejski", "tsue"], "Unia Europejska / UE"),
            (["ministerstwo zdrowia", "minister zdrowia"], "Minister / Min. Zdrowia"),
            (["ministerstwo finansów", "minister finansów"], "Minister / Min. Finansów"),
            (["rząd pis", "obecny rząd", "rząd"], "Rząd (ogólnie)"),
        ]
        for kws, label in rules:
            if any(k == sl or (len(k) >= 5 and k in sl) for k in kws):
                return label
        return s

    ent_series = atk_main["podmiot"].map(canon_entity)
    top_entities_all = (
        ent_series[ent_series.str.len() >= 3]
        .value_counts()
        .head(20)
        .to_dict()
    )
    mapped_via_parlamint = int((atk_main["cel_map_source"] == "parlamint_listPerson").sum())
    mapped_via_manual = int((atk_main["cel_map_source"] == "manual_politician").sum())

    # ================================================================
    # Result #5: Fightin' Words (Monroe et al. 2008) on attack segments
    # ================================================================
    fw = fightin_words(atk_main, group_col="party_major", top_k=18)
    with open(OUT_DIR / "fightin_words_per_party.json", "w", encoding="utf-8") as fh:
        json.dump(fw, fh, ensure_ascii=False, indent=2)

    # ================================================================
    # H5 / Result #6: Stability of H1 conclusion across ALL methods
    # (M1, M2, M3 SetFit-API, M3+ Full Probe, M4a Qwen 3.7 Flash, M4b DeepSeek V4.1 Flash) on the 29,646 stratified cohort!
    # ================================================================
    h5_base = working_h5[working_h5["sample_source"] == "stratified_main"][["seg_id", "party_major", "topic_group", "pop_weight"]].copy()
    m_join = h5_base.merge(m4[["seg_id", "atk"]].rename(columns={"atk": "m4b_atk"}), on="seg_id", how="inner")
    m_join = m_join.merge(m1[["seg_id", "atk"]].rename(columns={"atk": "m1_atk"}), on="seg_id", how="left")
    m_join = m_join.merge(m2[["seg_id", "atk"]].rename(columns={"atk": "m2_atk"}), on="seg_id", how="left")
    m_join = m_join.merge(m3[["seg_id", "atk", "atk_full"]].rename(columns={"atk": "m3_atk", "atk_full": "m3full_atk"}), on="seg_id", how="left")

    qwen_path = DATA_DIR / "preds_m4a_qwen_working.parquet"
    has_qwen = qwen_path.exists()
    inter_llm_30k = None
    if has_qwen:
        from sklearn.metrics import cohen_kappa_score
        m4a = pd.read_parquet(qwen_path)
        m_join = m_join.merge(m4a[["seg_id", "atk"]].rename(columns={"atk": "m4a_atk"}), on="seg_id", how="left")
        valid_q = m_join["m4a_atk"].notna()
        inter_llm_30k = {
            "n_compared": int(valid_q.sum()),
            "agreement_pct": round(float((m_join.loc[valid_q, "m4b_atk"] == m_join.loc[valid_q, "m4a_atk"]).mean() * 100), 2),
            "cohen_kappa": round(float(cohen_kappa_score(m_join.loc[valid_q, "m4b_atk"], m_join.loc[valid_q, "m4a_atk"])), 4),
        }
        print("Inter-LLM 30k agreement (DeepSeek V4.1 Flash vs Qwen 3.7 Flash):", inter_llm_30k)

    h5_methods = [
        ("M1: TF-IDF + LogReg", "m1_atk"),
        ("M2: Semantic Sim (BGE-M3)", "m2_atk"),
        ("M3: SetFit-API (few-shot)", "m3_atk"),
        ("M3+: BGE-M3 Probe (5-fold)", "m3full_atk"),
    ]
    if has_qwen:
        h5_methods.append(("M4a: Qwen 3.7 Flash", "m4a_atk"))
    h5_methods.append(("M4b: DeepSeek V4.1 Flash", "m4b_atk"))

    h5_results = []
    m4_party_rates = m_join.groupby("party_major")["m4b_atk"].mean()

    for label, col in h5_methods:
        sub_valid = m_join[m_join[col].notna()]
        e_sub = sub_valid[sub_valid["topic_group"] == "gospodarka"]
        f_sub = sub_valid[sub_valid["topic_group"] == "polityka_zagraniczna"]
        fe_sub = sub_valid[sub_valid["topic_group"].isin(["polityka_zagraniczna", "obronnosc"])]
        d_base = diff_two_props_ci(e_sub[col], e_sub["pop_weight"], f_sub[col], f_sub["pop_weight"])
        d_ext = diff_two_props_ci(e_sub[col], e_sub["pop_weight"], fe_sub[col], fe_sub["pop_weight"])

        p_diffs = {}
        for party in MAJOR_PARTIES:
            pe = e_sub[e_sub["party_major"] == party]
            pf = f_sub[f_sub["party_major"] == party]
            p_diffs[party] = diff_two_props_ci(pe[col], np.ones(len(pe)), pf[col], np.ones(len(pf)))["diff_pp"]

        pr = sub_valid.groupby("party_major")[col].mean()
        spearman_r = float(pr.corr(m4_party_rates, method="spearman"))

        h5_results.append(
            {
                "method": label,
                "col": col,
                "econ_pct": d_base["p1_pct"],
                "fp_pct": d_base["p2_pct"],
                "diff_pp": d_base["diff_pp"],
                "ci_lo_pp": d_base["ci_lo_pp"],
                "ci_hi_pp": d_base["ci_hi_pp"],
                "odds_ratio": d_base["odds_ratio"],
                "p_value": d_base["p_value"],
                "ext_diff_pp": d_ext["diff_pp"],
                "ext_ci_lo_pp": d_ext["ci_lo_pp"],
                "ext_ci_hi_pp": d_ext["ci_hi_pp"],
                "spearman_party_vs_m4": round(spearman_r, 3),
                "per_party_diff_pp": p_diffs,
            }
        )
    pd.DataFrame([{k: v for k, v in r.items() if k != "per_party_diff_pp"} for r in h5_results]).to_csv(
        OUT_DIR / "h5_method_stability.csv", index=False
    )

    # Yearly trend of attacks in Economy vs Foreign Policy (bonus insight!)
    yearly = []
    for yr in sorted(main_df["year"].unique()):
        for tg in ["gospodarka", "polityka_zagraniczna", "zdrowie", "migracje"]:
            sub = main_df[(main_df["year"] == yr) & (main_df["topic_group"] == tg)]
            if len(sub) >= 30:
                p, lo, hi, _ = weighted_prop_ci(sub["atk"], sub["pop_weight"])
                yearly.append({"year": int(yr), "topic": tg, "n": int(len(sub)), "atk_pct": round(p * 100, 2), "lo": round(lo * 100, 2), "hi": round(hi * 100, 2)})
    pd.DataFrame(yearly).to_csv(OUT_DIR / "rq2_yearly_trends.csv", index=False)

    # Save master JSON summary for slide generation & verification
    master = {
        "is_full_census": bool(is_full_census),
        "corpus_n_annotated": int(len(df)),
        "main_stratified_n": int(len(main_df)),
        "total_attacks_n": int(main_df["atk"].sum()),
        "homeless_census_n": int(len(hom)),
        "overall_attack_rate_weighted_pct": round(weighted_prop_ci(main_df["atk"], main_df["pop_weight"])[0] * 100, 2),
        "h1": {
            "base_weighted": h1_base_weighted,
            "base_unweighted": h1_base_unweighted,
            "extended_with_defense_weighted": h1_ext_weighted,
            "segment_topic_verified_weighted": h1_seg_verified,
            "utterance_level_any_attack": h1_utt_level,
            "clustered_logit_is_econ_coef": round(float(m_h1.params["is_econ"]), 4),
            "clustered_logit_is_econ_or": round(float(np.exp(m_h1.params["is_econ"])), 3),
            "clustered_logit_is_econ_p": float(m_h1.pvalues["is_econ"]),
            "topic_segment_match_pct": topic_match_rate,
        },
        "h2": {
            "lr_2topics_stat": round(lr_h2_2topics, 2),
            "lr_2topics_df": df_h2_2topics,
            "lr_2topics_p": p_h2_2topics,
            "lr_all6topics_stat": round(lr_h2_all, 2),
            "lr_all6topics_df": df_h2_all,
            "lr_all6topics_p": p_h2_all,
            "per_party_h1": per_party_h1,
        },
        "h3": {
            "chi2_all_topics": round(float(chi2_h3), 2),
            "dof_all_topics": int(dof_h3),
            "p_all_topics": float(p_h3),
            "cramers_v_all_topics": round(cramers_v_h3, 4),
            "chi2_econ_vs_fp": round(float(chi2_ef), 2),
            "p_econ_vs_fp": float(p_ef),
            "cramers_v_econ_vs_fp": round(cramers_v_ef, 4),
            "target_by_topic": target_by_topic,
            "top_entities_all": top_entities_all,
            "politicians_mapped_parlamint": mapped_via_parlamint,
            "politicians_mapped_manual": mapped_via_manual,
        },
        "homelessness_case_study": {
            "n_total": int(len(hom)),
            "summary": hom_row,
            "by_party": hom_by_party,
            "targets": hom_targets,
        },
        "h5": h5_results,
        "inter_llm_30k": inter_llm_30k,
        "topic_strategies": topic_strats,
        "party_overall": party_overall,
    }
    with open(DATA_DIR / "master_results.json", "w", encoding="utf-8") as fh:
        json.dump(master, fh, ensure_ascii=False, indent=2)

    print("\n================ MASTER ANALYSIS SUMMARY ================")
    print("H1 (Gospodarka vs Polityka zagraniczna, weighted):", h1_base_weighted)
    print("H1 (Extended w/ Defense, weighted):               ", h1_ext_weighted)
    print("H1 (Segment-topic verified, weighted):            ", h1_seg_verified)
    print("H1 (Utterance-level any attack):                  ", h1_utt_level)
    print("H2 (LR test interaction, 2 topics):               ", f"chi2={lr_h2_2topics:.1f}, df={df_h2_2topics}, p={p_h2_2topics:.2e}")
    print("H2 (LR test interaction, all 6 topics):           ", f"chi2={lr_h2_all:.1f}, df={df_h2_all}, p={p_h2_all:.2e}")
    print("H3 (Target x Topic chi2, all 6 topics):           ", f"chi2={chi2_h3:.1f}, V={cramers_v_h3:.3f}, p={p_h3:.2e}")
    print("H3 (Target x Topic, Econ vs FP):                  ", f"chi2={chi2_ef:.1f}, V={cramers_v_ef:.3f}, p={p_ef:.2e}")
    print("Homelessness case study (N=445):                  ", f"atk={hom_row['atk_pct']}%, emo={hom_row['emo_pct']}%, aut={hom_row['aut_pct']}%")
    print("\nH5 Method Stability (Gospodarka - Polityka zagraniczna):")
    for r in h5_results:
        print(f"  {r['method']:30s}: Econ={r['econ_pct']:5.1f}% vs FP={r['fp_pct']:5.1f}% -> Diff={r['diff_pp']:+5.1f} pp [{r['ci_lo_pp']:+.1f}, {r['ci_hi_pp']:+.1f}] (p={r['p_value']:.1e})")


if __name__ == "__main__":
    main()
