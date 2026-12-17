#!/usr/bin/env python3
"""
Step 7 (v2 — Keynote / Economist Editorial Redesign):
Generates 12 dedicated, single-focus, HUGE-FONT (12–15pt), zero-clutter, 300-DPI
Polish-locale figures (decimal commas!) tailored specifically to our 16-slide presentation.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    }
)

NAVY = "#0F2942"
CRIMSON = "#D0342C"
TEAL = "#0E7490"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_SLATE = "#CBD5E1"
GREEN = "#15803D"

PARTY_COLORS = {
    "PiS": "#1D4ED8",
    "KO": "#EA580C",
    "Lewica": "#DC2626",
    "KP-PSL": "#16A34A",
    "Konfederacja": "#1E293B",
    "Kukiz15": "#7C3AED",
}
PARTY_NAMES = {
    "PiS": "PiS",
    "KO": "KO",
    "Lewica": "Lewica",
    "KP-PSL": "KP-PSL",
    "Konfederacja": "Konfederacja",
    "Kukiz15": "Kukiz'15",
}
TOPIC_ORDER = ["gospodarka", "zdrowie", "mieszkalnictwo", "migracje", "polityka_zagraniczna", "obronnosc"]
TOPIC_PL = {
    "gospodarka": "Gospodarka",
    "zdrowie": "Zdrowie",
    "mieszkalnictwo": "Mieszkalnictwo",
    "migracje": "Migracje",
    "polityka_zagraniczna": "Polityka zagr.",
    "obronnosc": "Obronność",
    "bezdomnosc": "Bezdomność",
}


from decimal import Decimal, ROUND_HALF_UP

def pl(val: float, dec: int = 1) -> str:
    q = Decimal("10") ** (-dec)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    return f"{d:.{dec}f}".replace(".", ",")


def pl_s(val: float, dec: int = 1) -> str:
    q = Decimal("10") ** (-dec)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    sign = "+" if d > 0 else ("−" if d < 0 else "")
    return f"{sign}{abs(d):.{dec}f}".replace(".", ",")


# 1. RQ1 F1 + Kappa + Cost (Slide 4)
def make_01_rq1_f1_cost(rq1_df: pd.DataFrame):
    df = rq1_df.copy()
    name_map = {
        "M1: TF-IDF + LogReg": "M1: TF-IDF + Regresja log.",
        "M2: Semantic Sim (BGE-M3)": "M2: Podobieństwo sem. (BGE-M3)",
        "M3: SetFit-API (few-shot BGE-M3)": "M3: SetFit-API (few-shot)",
        "M3+: BGE-M3 Linear Probe (5-fold)": "M3+: BGE-M3 Linear Probe",
        "M4a: Qwen 3.7 Flash": "M4a: Qwen 3.7 Flash",
        "M4b: DeepSeek V4.1 Flash": "M4b: DeepSeek V4.1 Flash (wygrany)",
        "M4c: Gemini 2.5 Flash-Lite": "M4c: Gemini 2.5 Flash-Lite",
        "M4d: GPT-4o-mini": "M4d: GPT-4o-mini",
    }
    labels = [name_map.get(m, m) for m in df["method"]]
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(12.4, 5.2))
    h = 0.34
    cols_f1 = [CRIMSON if "DeepSeek" in m else (NAVY if m.startswith("M4") else "#64748B") for m in df["method"]]
    cols_k = ["#FCA5A5" if "DeepSeek" in m else ("#7DD3FC" if m.startswith("M4") else "#CBD5E1") for m in df["method"]]

    b1 = ax.barh(y - h / 2, df["atk_f1"], height=h, color=cols_f1, label="F1 — Atak na przeciwnika")
    b2 = ax.barh(y + h / 2, df["atk_kappa"], height=h, color=cols_k, label="Cohen's κ — Atak na przeciwnika")

    for i, (f1v, kv, mf1, cost, m) in enumerate(zip(df["atk_f1"], df["atk_kappa"], df["macro_f1_7strat"], df["cost_per_10k_usd"], df["method"])):
        is_w = "DeepSeek" in m
        c_str = f"${cost:.2f}".replace(".", ",") + " / 10k" if cost > 0 else "$0"
        ax.text(
            f1v + 0.015,
            i - h / 2,
            f"F1 = {pl(f1v,2)}   (κ = {pl(kv,2)}  |  7 strat. F1 = {pl(mf1,2)}  |  {c_str})",
            va="center",
            fontsize=10.8 if not is_w else 11.4,
            fontweight="bold" if is_w else "medium",
            color=CRIMSON if is_w else "#1E293B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    for tick, m in zip(ax.get_yticklabels(), df["method"]):
        if "DeepSeek" in m:
            tick.set_color(CRIMSON)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.56)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0,0", "0,2", "0,4", "0,6", "0,8", "1,0"], fontsize=11)
    ax.set_xlabel("Skuteczność klasyfikacji (ewaluacja względem Złotego Standardu, N = 600)", fontsize=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_01_rq1_f1_cost.png", bbox_inches="tight")
    plt.close()


# 2. RQ1 Party Bias Dumbbell (Slide 5)
def make_02_rq1_party_bias(rq1_det: dict):
    keys = [
        ("M2: Semantic Sim (BGE-M3)", "M2: Podobieństwo sem."),
        ("M3: SetFit-API (few-shot BGE-M3)", "M3: SetFit-API (few-shot)"),
        ("M1: TF-IDF + LogReg", "M1: TF-IDF + LogReg"),
        ("M3+: BGE-M3 Linear Probe (5-fold)", "M3+: BGE-M3 Probe"),
        ("M4b: DeepSeek V4.1 Flash", "M4b: DeepSeek V4.1 Flash (wygrany)"),
        ("M4a: Qwen 3.7 Flash", "M4a: Qwen 3.7 Flash"),
        ("M4c: Gemini 2.5 Flash-Lite", "M4c: Gemini 2.5 Flash-Lite"),
        ("M4d: GPT-4o-mini", "M4d: GPT-4o-mini"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    ax.axvspan(-3, 3, color="#DCFCE7", alpha=0.65, zorder=0, label="Strefa neutralna (±3 p.p.)")
    ax.axvline(0, color=GREEN, linestyle="--", linewidth=1.6, zorder=1)

    y = np.arange(len(keys))
    for i, (k, lbl) in enumerate(keys):
        bs = rq1_det[k]["party_audit"]["by_status"]
        co = bs["Coalition"]["bias_pp"]
        op = bs["Opposition"]["bias_pp"]
        is_w = "DeepSeek" in k
        ax.plot([co, op], [i, i], color="#94A3B8" if not is_w else GREEN, linewidth=3.2 if is_w else 2.4, zorder=2)
        ax.scatter(co, i, s=170 if is_w else 135, color="#1D4ED8", edgecolors="white", linewidth=1.6, zorder=4, label="Koalicja (PiS)" if i == 0 else None)
        ax.scatter(op, i, s=170 if is_w else 135, color="#EA580C", edgecolors="white", linewidth=1.6, zorder=4, label="Opozycja (5 klubów)" if i == 0 else None)

        # Clean non-overlapping labels
        if abs(co - op) < 2.8:
            ax.text(max(co, op) + 1.1, i, f"PiS {pl_s(co)}  |  Opoz. {pl_s(op)} p.p.", va="center", ha="left",
                    fontsize=10.8, fontweight="bold" if is_w else "medium", color=GREEN if is_w else "#1E293B")
        else:
            left_v, right_v = (co, op) if co < op else (op, co)
            left_c, right_c = ("#1D4ED8", "#EA580C") if co < op else ("#EA580C", "#1D4ED8")
            ax.text(left_v - 0.9, i, f"{pl_s(left_v)} p.p.", va="center", ha="right", fontsize=10.4, fontweight="bold", color=left_c)
            ax.text(right_v + 0.9, i, f"{pl_s(right_v)} p.p.", va="center", ha="left", fontsize=10.4, fontweight="bold", color=right_c)

    ax.set_yticks(y)
    ax.set_yticklabels([x[1] for x in keys], fontsize=11.8, fontweight="bold")
    for tick, (k, _) in zip(ax.get_yticklabels(), keys):
        if "DeepSeek" in k:
            tick.set_color(GREEN)
    ax.invert_yaxis()
    ax.set_xlim(-25, 29)
    ax.set_xlabel("Systematyczne obciążenie detekcji ataku: pred − prawda (p.p.)", fontsize=12)
    ax.text(-23.5, -0.78, "← Zaniża liczbę ataków (zbyt zachowawczy)", fontsize=10.5, color="#B91C1C", fontweight="bold")
    ax.text(27.5, -0.78, "Zawyża liczbę ataków (fałszywe alarmy) →", fontsize=10.5, color="#1D4ED8", fontweight="bold", ha="right")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=10.8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_02_rq1_party_bias.png", bbox_inches="tight")
    plt.close()


# 3. H1 Robustness Forest Plot (Slide 6)
def make_03_h1_robustness(master: dict):
    h1 = master["h1"]
    rows = [
        ("Pełny spis 100%\n(Gosp. vs Pol. zagr.)", h1["base_weighted"], CRIMSON),
        ("Wariant rozszerzony\n(Gosp. vs Pol. zagr. + Obronność)", h1["extended_with_defense_weighted"], TEAL),
        ("Weryfikacja segmentu CAP\n(tylko akapity potwierdzone tematycznie)", h1["segment_topic_verified_weighted"], NAVY),
        ("Agregacja całych wypowiedzi\n(≥1 atak w wystąpieniu)", h1["utterance_level_any_attack"], "#7C3AED"),
    ]
    fig, ax = plt.subplots(figsize=(11.8, 4.1))
    ax.axvspan(-14, 0, color="#FEF2F2", alpha=0.65, zorder=0)
    ax.axvspan(0, 6.5, color="#F0FDF4", alpha=0.55, zorder=0)
    ax.axvline(0, color="#0F172A", linestyle="--", linewidth=1.6, zorder=1)

    y = np.arange(len(rows))
    for i, (lbl, d, col) in enumerate(rows):
        diff = d["diff_pp"]
        lo = d["ci_lo_pp"]
        hi = d["ci_hi_pp"]
        ax.errorbar(diff, i, xerr=[[diff - lo], [hi - diff]], fmt="o", color=col, markersize=11, capsize=6, elinewidth=3.0, zorder=3)
        ax.text(
            lo - 0.35,
            i,
            f"{pl_s(diff)} p.p.",
            va="center",
            ha="right",
            fontsize=12,
            fontweight="bold",
            color=col,
        )
        ax.text(
            0.35,
            i,
            f"Gosp. {pl(d['p1_pct'])}%  vs  PZ {pl(d['p2_pct'])}%  (OR = {pl(d['odds_ratio'],2)})",
            va="center",
            ha="left",
            fontsize=10.8,
            color="#334155",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-14.8, 9.5)
    ax.set_xlabel("Różnica odsetka ataków: Δ = Gospodarka − Polityka zagraniczna (p.p., z 95% CI)", fontsize=11.5)
    ax.text(-14.2, -0.62, "← Więcej ataków w POLITYCE ZAGRANICZNEJ", fontsize=10.5, fontweight="bold", color=CRIMSON)
    ax.text(0.4, -0.62, "Więcej w GOSPODARCE (oczekiwanie H1) →", fontsize=10.2, fontweight="bold", color=GREEN)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_03_h1_robustness.png", bbox_inches="tight")
    plt.close()


# 4. Yearly Timeline 2015-2022 (Slide 7)
def make_04_yearly_timeline(yearly_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    g = yearly_df[yearly_df["topic"] == "gospodarka"].sort_values("year")
    pz = yearly_df[yearly_df["topic"] == "polityka_zagraniczna"].sort_values("year")
    mig = yearly_df[yearly_df["topic"] == "migracje"].sort_values("year")

    ax.plot(pz["year"], pz["atk_pct"], marker="s", markersize=9, linewidth=3.4, color=TEAL, zorder=4)
    ax.fill_between(pz["year"], pz["lo"], pz["hi"], color=TEAL, alpha=0.13)
    ax.plot(g["year"], g["atk_pct"], marker="o", markersize=9, linewidth=3.4, color=CRIMSON, zorder=4)
    ax.fill_between(g["year"], g["lo"], g["hi"], color=CRIMSON, alpha=0.13)
    ax.plot(mig["year"], mig["atk_pct"], marker="D", markersize=6.5, linewidth=2.0, linestyle="--", color=AMBER, alpha=0.85, zorder=3)

    # Direct clean end-of-line labels
    ax.text(2022.12, g["atk_pct"].iloc[-1] + 0.6, f"Gospodarka\n{pl(g['atk_pct'].iloc[-1])}%", color=CRIMSON, fontsize=12, fontweight="bold", va="center")
    ax.text(2022.12, pz["atk_pct"].iloc[-1] - 0.8, f"Polityka zagr.\n{pl(pz['atk_pct'].iloc[-1])}%", color=TEAL, fontsize=12, fontweight="bold", va="center")
    ax.text(2022.12, mig["atk_pct"].iloc[-1], f"Migracje\n{pl(mig['atk_pct'].iloc[-1])}%", color=AMBER, fontsize=11, fontweight="bold", va="center")

    # Key event callouts dynamically synced to 100% census data!
    pz_21 = float(pz[pz["year"] == 2021]["atk_pct"].iloc[0])
    pz_22 = float(pz[pz["year"] == 2022]["atk_pct"].iloc[0])
    g_22 = float(g[g["year"] == 2022]["atk_pct"].iloc[0])
    dpz = pz_22 - pz_21
    ax.annotate(f"Szczyt sporu z UE i KPO\n+ kryzys na granicy ({pl(pz_21)}%)",
                xy=(2021, pz_21), xytext=(2019.05, 67.2),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.8),
                fontsize=11, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.35", fc="#ECFEFF", ec="#A5F3FC"))

    ax.annotate(f"2022: Wojna w Ukrainie\nwygasza ataki w PZ ({pl_s(dpz)} p.p.)\na inflacja podbija gospodarkę ({pl(g_22)}%)",
                xy=(2022, pz_22), xytext=(2019.35, 13.5),
                arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.8, connectionstyle="arc3,rad=-0.18"),
                fontsize=10.6, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.4", fc="#FEF2F2", ec="#FECACA"))

    ax.axvline(2019, color="#CBD5E1", linestyle=":", linewidth=1.4)
    ax.text(2018.92, 68.5, "Wybory 2019", fontsize=10, color=SLATE, ha="right")
    ax.axvline(2020, color="#CBD5E1", linestyle=":", linewidth=1.4)
    ax.text(2020.07, 5.5, "COVID-19", fontsize=10, color=SLATE)

    ax.set_xlim(2014.8, 2023.2)
    ax.set_ylim(3, 74)
    ax.set_xticks(range(2015, 2023))
    ax.set_ylabel("Odsetek segmentów z atakiem (%)", fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_04_yearly_timeline.png", bbox_inches="tight")
    plt.close()


# 5. Clean Full-Slide Party x Topic Heatmap (Slide 8)
def make_05_heatmap_clean(heat_df: pd.DataFrame):
    # Sort parties dynamically by unweighted mean attack rate across 6 topics (most -> least combative)
    t_cols = ["polityka_zagraniczna", "obronnosc", "gospodarka", "zdrowie", "mieszkalnictwo", "migracje"]
    piv_raw = heat_df.pivot(index="party", columns="topic", values="atk_pct")[t_cols]
    p_sorted = piv_raw.mean(axis=1).sort_values(ascending=False).index.tolist()
    piv = piv_raw.loc[p_sorted]
    piv_lo = heat_df.pivot(index="party", columns="topic", values="ci_lo").loc[p_sorted, t_cols]
    piv_hi = heat_df.pivot(index="party", columns="topic", values="ci_hi").loc[p_sorted, t_cols]

    fig, ax = plt.subplots(figsize=(12.2, 5.4))
    im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto", vmin=15, vmax=83)

    for i in range(len(p_sorted)):
        for j in range(len(t_cols)):
            v, lo, hi = piv.values[i, j], piv_lo.values[i, j], piv_hi.values[i, j]
            tc = "white" if v > 56 else "#0F172A"
            ax.text(j, i - 0.10, f"{pl(v)}%", ha="center", va="center", color=tc, fontsize=14.5, fontweight="bold")
            ax.text(j, i + 0.25, f"[{lo:.0f}–{hi:.0f}%]", ha="center", va="center", color=tc, fontsize=9.8, alpha=0.88)

    # Frame key comparison columns: Polityka zagr. (0) & Gospodarka (2)
    for cidx, ec in [(0, TEAL), (2, NAVY)]:
        ax.add_patch(mpatches.Rectangle((cidx - 0.5, -0.5), 1, len(p_sorted), fill=False, edgecolor=ec, linewidth=2.8))

    ax.set_xticks(np.arange(len(t_cols)))
    ax.set_xticklabels([TOPIC_PL[t] for t in t_cols], fontsize=12.5, fontweight="bold")
    ax.set_yticks(np.arange(len(p_sorted)))
    ax.set_yticklabels([PARTY_NAMES[p] for p in p_sorted], fontsize=12.8, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("% segmentów z atakiem", fontsize=11.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_05_heatmap_clean.png", bbox_inches="tight")
    plt.close()


# 6. Dedicated H2 Per-Party Effect Chart (Slide 9)
def make_06_h2_party_diff(master: dict):
    per_p = master["h2"]["per_party_h1"]
    order = sorted(per_p.keys(), key=lambda p: per_p[p]["diff_pp"])
    fig, ax = plt.subplots(figsize=(12.2, 5.0))
    ax.axvline(0, color="#0F172A", linestyle="--", linewidth=1.6, zorder=1)
    y = np.arange(len(order))

    for i, p in enumerate(order):
        d = per_p[p]
        diff, lo, hi = d["diff_pp"], d["ci_lo_pp"], d["ci_hi_pp"]
        col = TEAL if diff < 0 else CRIMSON
        ax.barh(i, diff, height=0.56, color=col, alpha=0.88, zorder=2)
        ax.errorbar(diff, i, xerr=[[diff - lo], [hi - diff]], fmt="none", ecolor="#0F172A", elinewidth=2.2, capsize=5, zorder=3)
        sig = " ***" if d["p_value"] < 0.001 else (" *" if d["p_value"] < 0.05 else " (n.i.)")
        if diff < 0:
            ax.text(lo - 0.6, i, f"{pl_s(diff)} p.p.{sig}", va="center", ha="right", fontsize=12.2, fontweight="bold", color=col)
            x_rhs = max(0.6, hi + 0.6)
            ax.text(x_rhs, i, f"Gosp. {pl(d['p1_pct'])}%  vs  PZ {pl(d['p2_pct'])}%", va="center", ha="left", fontsize=11, color="#334155")
        else:
            ax.text(hi + 0.6, i, f"{pl_s(diff)} p.p.{sig}   (Gosp. {pl(d['p1_pct'])}% vs PZ {pl(d['p2_pct'])}%)", va="center", ha="left", fontsize=11.8, fontweight="bold", color=col)

    ax.set_yticks(y)
    ax.set_yticklabels([PARTY_NAMES[p] for p in order], fontsize=13, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-23.5, 22.5)
    ax.set_xlabel("Δ = Gospodarka − Polityka zagraniczna (p.p., z 95% CI)", fontsize=12)
    ax.text(-22.8, -0.68, "← Silniejsze ataki w POLITYCE ZAGRANICZNEJ", fontsize=11, fontweight="bold", color=TEAL)
    ax.text(22.0, -0.68, "Silniejsze w GOSPODARCE →", fontsize=11, fontweight="bold", color=CRIMSON, ha="right")
    ax.grid(axis="x", linestyle="--", alpha=0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_06_h2_party_diff.png", bbox_inches="tight")
    plt.close()


# 7. 7 Strategies Substitution Matrix (Slide 10)
def make_07_strategies(topic_strats_df: pd.DataFrame):
    # Dynamically sort topics strictly descending by attack rate!
    df_t = topic_strats_df.set_index("topic").sort_values("atk_pct", ascending=False)
    t_ord = df_t.index.tolist()
    s_keys = ["atk", "leg", "aut", "emo", "mko", "odw", "uni"]
    s_lbls = ["Atak na\nprzeciwnika*", "Legitymizacja\ndziałań", "Odwołanie do\nautorytetu", "Odwołanie\ndo emocji", "My kontra\noni", "Odwracanie\nodpowiedz.", "Unikanie\nodpowiedzi"]
    mat = df_t[[f"{k}_pct" for k in s_keys]].values

    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    im = ax.imshow(mat, cmap="PuBuGn", aspect="auto", vmin=0, vmax=52)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v > 31 else "#0F172A"
            ax.text(j, i, f"{pl(v)}%", ha="center", va="center", color=tc, fontsize=12.5, fontweight="bold")

    # Subtle highlight on Attack col (0) and Legitimization col (1)
    ax.add_patch(mpatches.Rectangle((-0.5, -0.5), 1, len(t_ord), fill=False, edgecolor=CRIMSON, linewidth=2.2))
    ax.add_patch(mpatches.Rectangle((0.5, -0.5), 1, len(t_ord), fill=False, edgecolor=TEAL, linewidth=2.2))

    ax.set_xticks(np.arange(len(s_keys)))
    ax.set_xticklabels(s_lbls, fontsize=11.2, fontweight="bold")
    ax.set_yticks(np.arange(len(t_ord)))
    ax.set_yticklabels([TOPIC_PL[t] + (" (N=445)" if t == "bezdomnosc" else "") for t in t_ord], fontsize=12, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("% segmentów ze strategią", fontsize=11)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_07_strategies.png", bbox_inches="tight")
    plt.close()


# 8. Homelessness Case Study Profile (Slide 11)
def make_08_homelessness(topic_strats_df: pd.DataFrame):
    df_t = topic_strats_df.set_index("topic")
    focus = [("leg", "Legitymizacja\ndziałań"), ("aut", "Odwołanie do\nautorytetu"), ("emo", "Odwołanie\ndo emocji"), ("atk", "Atak na\nprzeciwnika*"), ("mko", "My kontra\noni")]
    y = np.arange(len(focus))
    h = 0.26

    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    v_hom = [df_t.loc["bezdomnosc", f"{k}_pct"] for k, _ in focus]
    v_mie = [df_t.loc["mieszkalnictwo", f"{k}_pct"] for k, _ in focus]
    v_pz = [df_t.loc["polityka_zagraniczna", f"{k}_pct"] for k, _ in focus]

    ax.barh(y - h, v_hom, height=h, color=CRIMSON, label="Bezdomność (N = 445)")
    ax.barh(y, v_mie, height=h, color=AMBER, alpha=0.85, label="Mieszkalnictwo")
    ax.barh(y + h, v_pz, height=h, color=TEAL, alpha=0.85, label="Polityka zagraniczna")

    for i, (vh, vp) in enumerate(zip(v_hom, v_pz)):
        ax.text(vh + 0.8, i - h, f"{pl(vh)}%", va="center", fontsize=11, fontweight="bold", color=CRIMSON)
        ax.text(vp + 0.8, i + h, f"{pl(vp)}%", va="center", fontsize=10, color=TEAL)

    ax.set_yticks(y)
    ax.set_yticklabels([l for _, l in focus], fontsize=11.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 56)
    ax.set_xlabel("Odsetek segmentów (%)", fontsize=11.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=10.2)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_08_homelessness.png", bbox_inches="tight")
    plt.close()


# 9. Mathematically Exact, Zero-Crossing Directed Networks (Slide 12)
def _draw_bezier_edge(ax, p0, p2, bend: float, color: str, lw: float, alpha: float, label: str = "", t_lbl: float = 0.50, shrink_start: float = 0.17, shrink_end: float = 0.18):
    """
    Draw an explicit quadratic Bezier curve from p0 -> p2 with perpendicular control offset `bend`
    and place `label` EXACTLY on the curve at parameter `t_lbl`!
    Guaranteed 100% alignment between every arrow and its own percentage badge.
    """
    p0 = np.asarray(p0, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    d = p2 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    u = d / L
    # Unit normal pointing to the LEFT of p0 -> p2
    n = np.array([-u[1], u[0]])
    # Control point of quadratic Bezier
    ctrl = (p0 + p2) / 2.0 + bend * L * n

    def B(t):
        return ((1.0 - t) ** 2) * p0 + 2.0 * (1.0 - t) * t * ctrl + (t ** 2) * p2

    # Trim endpoints slightly so arrows start/end cleanly outside rounded node pills
    t0 = min(0.28, shrink_start / L)
    t1 = max(0.72, 1.0 - shrink_end / L)
    ts = np.linspace(t0, t1, 80)
    pts = np.array([B(t) for t in ts])

    # Shaft up to just before the arrowhead
    ax.plot(pts[:-3, 0], pts[:-3, 1], color=color, linewidth=lw, alpha=alpha, solid_capstyle="round", zorder=2)
    # Crisp arrowhead aligned with final tangent of the curve
    ax.annotate(
        "",
        xy=(pts[-1, 0], pts[-1, 1]),
        xytext=(pts[-5, 0], pts[-5, 1]),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.62,head_width=0.38",
            color=color,
            lw=lw,
            alpha=alpha,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=3,
    )

    if label:
        lp = B(t_lbl)
        ax.text(
            lp[0],
            lp[1],
            label,
            fontsize=9.4,
            fontweight="bold",
            color=color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=1.0, alpha=0.97),
            zorder=7,
        )


def _draw_clean_net(ax, edges_df: pd.DataFrame, title: str, show_ue: bool):
    # Mathematically planar ZERO-CROSSING layout for both Panel A and Panel B:
    # - Rząd / PiS at upper-center
    # - PiS targets Poprzednie rządy & Opozycja ogólnie on FAR LEFT
    # - UE / Zagranica sits cleanly INSIDE the triangle (Rząd/PiS, Konfederacja, Lewica) -> zero crossings!
    # - Kukiz'15, KP-PSL, KO / PO fan cleanly across the RIGHT side -> zero crossings!
    pos = {
        "Rząd / PiS": (0.08, 1.05),
        "Poprzednie rządy": (-1.18, 0.92),
        "Opozycja ogólnie": (-1.26, 0.16),
        "Konfederacja": (-1.00, -1.06),
        "UE / Zagranica": (-0.24, -0.32),
        "Lewica": (0.14, -1.16),
        "Kukiz'15": (0.94, -0.96),
        "KP-PSL": (1.34, -0.18),
        "KO / PO": (1.28, 0.68),
    }
    node_colors = {
        "Rząd / PiS": PARTY_COLORS["PiS"],
        "KO / PO": PARTY_COLORS["KO"],
        "KP-PSL": PARTY_COLORS["KP-PSL"],
        "Lewica": PARTY_COLORS["Lewica"],
        "Konfederacja": PARTY_COLORS["Konfederacja"],
        "Kukiz'15": PARTY_COLORS["Kukiz15"],
        "Poprzednie rządy": "#475569",
        "Opozycja ogólnie": "#64748B",
        "UE / Zagranica": "#0284C7",
    }

    # Filter edges >= 10% of source party's attacks (exclude self-loops)
    sub = edges_df[(edges_df["share_of_source_pct"] >= 10.0) & (edges_df["source"] != edges_df["target"])].copy()
    sub = sub[sub["source"].isin(pos) & sub["target"].isin(pos)]
    active = set(sub["source"]).union(set(sub["target"]))
    if show_ue:
        active.add("UE / Zagranica")

    # Explicit per-edge (bend, t_lbl, shrink_start, shrink_end) guaranteeing ZERO crossings & ZERO overlaps
    edge_style = {
        ("Rząd / PiS", "Poprzednie rządy"): (-0.16, 0.50, 0.25, 0.36),
        ("Rząd / PiS", "Opozycja ogólnie"): (-0.14, 0.48, 0.26, 0.36),
        ("Rząd / PiS", "UE / Zagranica"): (-0.04, 0.48, 0.25, 0.32),
        ("Rząd / PiS", "KO / PO"): (0.22, 0.50, 0.24, 0.26),
        ("KO / PO", "Rząd / PiS"): (0.20, 0.48, 0.24, 0.26),
        ("KP-PSL", "Rząd / PiS"): (-0.05, 0.44, 0.24, 0.28),
        ("Kukiz'15", "Rząd / PiS"): (-0.06, 0.42, 0.24, 0.28),
        ("Lewica", "Rząd / PiS"): (-0.15 if show_ue else -0.05, 0.45, 0.22, 0.28),
        ("Konfederacja", "Rząd / PiS"): (0.14 if show_ue else 0.05, 0.45, 0.26, 0.28),
        ("Konfederacja", "UE / Zagranica"): (-0.08, 0.52, 0.26, 0.30),
        ("Lewica", "UE / Zagranica"): (-0.08, 0.54, 0.24, 0.30),
    }

    for _, row in sub.iterrows():
        s, t, pct = row["source"], row["target"], row["share_of_source_pct"]
        bend, t_lbl, sh_a, sh_b = edge_style.get((s, t), (0.10, 0.50, 0.24, 0.28))
        lw = 1.4 + pct / 22.0
        alpha = min(0.95, 0.48 + pct / 110.0)
        col = node_colors.get(s, SLATE)
        _draw_bezier_edge(
            ax,
            pos[s],
            pos[t],
            bend=bend,
            color=col,
            lw=lw,
            alpha=alpha,
            label=f"{pct:.0f}%",
            t_lbl=t_lbl,
            shrink_start=sh_a,
            shrink_end=sh_b,
        )

    for node in active:
        x, y = pos[node]
        is_p = node in {"Rząd / PiS", "KO / PO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz'15"}
        fc = node_colors.get(node, SLATE)
        lbl = node.replace(" / ", " /\n") if node == "UE / Zagranica" else node
        ax.text(
            x,
            y,
            lbl,
            ha="center",
            va="center",
            color="white",
            fontsize=10.0 if is_p else 9.2,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.45" if is_p else "round,pad=0.38",
                fc=fc,
                ec="white" if is_p else "#0F172A",
                lw=2.0 if is_p else 1.5,
            ),
            zorder=8,
        )

    ax.set_xlim(-1.74, 1.76)
    ax.set_ylim(-1.38, 1.32)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color=NAVY, fontsize=14.0, fontweight="bold", pad=6)


def make_09_networks(edges_econ: pd.DataFrame, edges_fp: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))
    _draw_clean_net(ax1, edges_econ, "A. Gospodarka — front domowy (→ Rząd / PiS)", show_ue=False)
    _draw_clean_net(ax2, edges_fp, "B. Polityka zagraniczna — otwarcie frontu na UE", show_ue=True)
    plt.tight_layout(w_pad=0.6)
    plt.savefig(FIG_DIR / "v2_09_networks.png", bbox_inches="tight")
    plt.close()


# 10. Stacked Targets by Topic (Slide 13 left)
def make_10_h3_targets(master: dict):
    topics = ["gospodarka", "zdrowie", "mieszkalnictwo", "obronnosc", "migracje", "polityka_zagraniczna"]
    buckets = [
        ("Rząd / PiS", ["rzad_obecny", "partia_pis"], "#1D4ED8"),
        ("KO / PO", ["partia_ko"], "#EA580C"),
        ("Poprz. rządy", ["poprzednie_rzady"], "#64748B"),
        ("Opozycja / inne partie", ["opozycja_ogolnie", "partia_lewica", "partia_psl", "partia_konfederacja", "partia_kukiz15"], "#F59E0B"),
        ("UE / Zagranica", ["ue_zagranica"], "#0284C7"),
        ("Inne", ["inne"], "#CBD5E1"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    y = np.arange(len(topics))
    left = np.zeros(len(topics))
    for lbl, keys, col in buckets:
        vals = np.array([sum(master["h3"]["target_by_topic"][tg]["shares_pct"].get(k, 0.0) for k in keys) for tg in topics])
        ax.barh(y, vals, left=left, height=0.60, color=col, label=lbl, edgecolor="white", linewidth=0.9)
        for yi, v, l in zip(y, vals, left):
            if v >= 7.5:
                tc = "white" if col not in ("#CBD5E1", "#F59E0B") else "#0F172A"
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color=tc, fontsize=10.8, fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([TOPIC_PL[t] for t in topics], fontsize=11.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Udział celu w atakach danego tematu (% pełnego spisu)", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, frameon=False, fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_10_h3_targets.png", bbox_inches="tight")
    plt.close()


# 11. Fightin' Words Top 6 per Party (Slide 14 — HUGE readable words!)
def make_11_fightin_words(fw: dict):
    order = ["PiS", "KO", "Lewica", "KP-PSL", "Konfederacja", "Kukiz15"]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 5.4))
    for ax, p in zip(axes.flatten(), order):
        items = fw.get(p, [])[:6]
        words = [x["word"] for x in items][::-1]
        zs = [x["z_score"] for x in items][::-1]
        col = PARTY_COLORS[p]
        y = np.arange(len(words))
        ax.hlines(y, 0, zs, color=col, alpha=0.5, linewidth=3.4)
        ax.scatter(zs, y, color=col, s=110, zorder=3)
        for yi, zv in zip(y, zs):
            ax.text(zv + max(zs) * 0.04, yi, f"{pl(zv)}", va="center", fontsize=10.5, fontweight="bold", color="#334155")
        ax.set_yticks(y)
        ax.set_yticklabels(words, fontsize=12.5, fontweight="bold")
        ax.set_xlim(0, max(zs) * 1.28)
        ax.set_title(PARTY_NAMES[p], color=col, fontsize=14, fontweight="bold", loc="left", pad=6)
        ax.grid(axis="x", linestyle="--", alpha=0.28)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=9.5)
    plt.tight_layout(h_pad=1.6, w_pad=2.0)
    plt.savefig(FIG_DIR / "v2_11_fightin_words.png", bbox_inches="tight")
    plt.close()


# 12. H5 Method Stability Forest Plot (Slide 15 — Full slide!)
def make_12_h5_forest(master: dict):
    h5 = master["h5"]
    name_map = {
        "M1: TF-IDF + LogReg": "M1: TF-IDF + Regresja log.",
        "M2: Semantic Sim (BGE-M3)": "M2: Podobieństwo sem. (BGE-M3)",
        "M3: SetFit-API (few-shot)": "M3: SetFit-API (few-shot)",
        "M3+: BGE-M3 Probe (5-fold)": "M3+: BGE-M3 Linear Probe",
        "M4a: Qwen 3.7 Flash": "M4a: Qwen 3.7 Flash (LLM)",
        "M4b: DeepSeek V4.1 Flash": "M4b: DeepSeek V4.1 Flash (wygrany)",
    }
    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    ax.axvspan(-5.8, -2.5, color="#ECFDF5", alpha=0.75, zorder=0, label="Pasmo zgodne z M4b (−4,4 p.p.)")
    ax.axvline(0, color="#0F172A", linestyle="--", linewidth=1.6, zorder=1)

    y = np.arange(len(h5))
    for i, r in enumerate(h5):
        m = r["method"]
        is_m4b = "M4b" in m
        is_m2 = "M2:" in m
        col = CRIMSON if is_m4b else (AMBER if is_m2 else ("#7C3AED" if "M4a" in m else NAVY))
        ax.errorbar(
            r["diff_pp"], i,
            xerr=[[r["diff_pp"] - r["ci_lo_pp"]], [r["ci_hi_pp"] - r["diff_pp"]]],
            fmt="o", color=col, markersize=11 if is_m4b else 9.5, capsize=5.5, elinewidth=2.8, zorder=3,
        )
        note = "  ← zawyża efekt ~2,6×!" if is_m2 else ""
        ax.text(
            0.45, i,
            f"{pl_s(r['diff_pp'])} p.p.   (Gosp. {pl(r['econ_pct'])}% vs PZ {pl(r['fp_pct'])}%  |  OR = {pl(r['odds_ratio'],2)}){note}",
            va="center", ha="left",
            fontsize=11.2 if not is_m4b else 11.8,
            fontweight="bold" if (is_m4b or is_m2) else "medium",
            color=col if (is_m4b or is_m2) else "#1E293B",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([name_map.get(r["method"], r["method"]) for r in h5], fontsize=12, fontweight="bold")
    for tick, r in zip(ax.get_yticklabels(), h5):
        if "M4b" in r["method"]:
            tick.set_color(CRIMSON)
    ax.invert_yaxis()
    ax.set_xlim(-15.2, 21.0)
    ax.set_xticks([-15, -10, -5, 0])
    ax.set_xticklabels(["−15", "−10", "−5", "0"], fontsize=11.5)
    ax.set_xlabel("Efekt H1: Δ = Gospodarka − Polityka zagraniczna (p.p., z 95% CI, N = 29 646)", fontsize=12)
    ax.text(-14.8, -0.68, "← Wszystkie 6 metod zgodnie: więcej ataków w Polityce zagranicznej (p < 0,004)", fontsize=11, fontweight="bold", color=NAVY)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "v2_12_h5_forest.png", bbox_inches="tight")
    plt.close()


def main():
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    rq1_det = json.loads((DATA_DIR / "rq1_detailed.json").read_text())
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    heat_df = pd.read_csv(OUT_DIR / "rq2_party_topic_attacks.csv")
    ts_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv")
    edges_econ = pd.read_csv(OUT_DIR / "rq3_edges_gospodarka.csv")
    edges_fp = pd.read_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv")
    fw = json.loads((OUT_DIR / "fightin_words_per_party.json").read_text())
    yearly_df = pd.read_csv(OUT_DIR / "rq2_yearly_trends.csv")

    make_01_rq1_f1_cost(rq1_df)
    make_02_rq1_party_bias(rq1_det)
    make_03_h1_robustness(master)
    make_04_yearly_timeline(yearly_df)
    make_05_heatmap_clean(heat_df)
    make_06_h2_party_diff(master)
    make_07_strategies(ts_df)
    make_08_homelessness(ts_df)
    make_09_networks(edges_econ, edges_fp)
    make_10_h3_targets(master)
    make_11_fightin_words(fw)
    make_12_h5_forest(master)
    print("Generated all 12 v2 Keynote-grade 300-DPI figures!")


if __name__ == "__main__":
    main()
