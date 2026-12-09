#!/usr/bin/env python3
"""
Step 7: Generate publication-grade 300-DPI figures for the presentation & deliverables.
All labels in crisp Polish, cohesive editorial color palette, zero text overlap.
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

# Global editorial styling
plt.rcParams.update(
    {
        "font.family": "IBM Plex Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "savefig.dpi": 300,
    }
)

NAVY = "#0F2942"
CRIMSON = "#C83E37"
TEAL = "#1E6B7B"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"

PARTY_COLORS = {
    "PiS": "#1D4ED8",
    "KO": "#EA580C",
    "Lewica": "#DC2626",
    "KP-PSL": "#16A34A",
    "Konfederacja": "#1E293B",
    "Kukiz15": "#7C3AED",
}

PARTY_ORDER = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]
TOPIC_ORDER = ["gospodarka", "zdrowie", "mieszkalnictwo", "migracje", "polityka_zagraniczna", "obronnosc"]
TOPIC_PL = {
    "gospodarka": "Gospodarka",
    "zdrowie": "Zdrowie",
    "mieszkalnictwo": "Mieszkalnictwo",
    "migracje": "Migracje",
    "polityka_zagraniczna": "Polityka zagr.",
    "obronnosc": "Obronność",
    "bezdomnosc": "Bezdomność\n(studium przyp.)",
}
STRAT_PL = {
    "atk": "Atak na przeciwnika*",
    "emo": "Odwołanie do emocji",
    "aut": "Odwołanie do autorytetu",
    "mko": "My kontra oni",
    "odw": "Odwracanie odpow.",
    "uni": "Unikanie odpowiedzi",
    "leg": "Legitymizacja działań",
}


def fig1_rq1_methods(rq1_df: pd.DataFrame, rq1_det: dict, winner_label: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left panel: F1 (Attack), Kappa (Attack), Macro-F1 (7 strat)
    df = rq1_df.copy()
    short_names = [
        m.replace("M1: TF-IDF + LogReg", "M1: TF-IDF\n+ LogReg")
        .replace("M2: Semantic Sim (BGE-M3)", "M2: Podobieństwo\nsem. (BGE-M3)")
        .replace("M3: SetFit-API (few-shot BGE-M3)", "M3: SetFit-API\n(few-shot)")
        .replace("M3+: BGE-M3 Linear Probe (5-fold)", "M3+: BGE-M3\nProbe (5-fold)")
        .replace("M4a: Qwen 3.7 Flash", "M4a: Qwen 3.7\nFlash")
        .replace("M4b: DeepSeek V4.1 Flash", "M4b: DeepSeek\nV4.1 Flash")
        .replace("M4c: Gemini 2.5 Flash-Lite", "M4c: Gemini 2.5\nFlash-Lite")
        .replace("M4d: GPT-4o-mini", "M4d: GPT-4o\nmini")
        for m in df["method"]
    ]
    y = np.arange(len(df))
    h = 0.26

    b1 = ax1.barh(y + h, df["atk_f1"], height=h, color=NAVY, label="F1 (Atak na przeciwnika)")
    b2 = ax1.barh(y, df["atk_kappa"], height=h, color=TEAL, label="Cohen's κ (Atak)")
    b3 = ax1.barh(y - h, df["macro_f1_7strat"], height=h, color=AMBER, alpha=0.9, label="Macro-F1 (7 strategii)")

    for bar, cost in zip(b1, df["cost_per_10k_usd"]):
        w = bar.get_width()
        cost_txt = f"${cost:.2f}/10k" if cost > 0 else "$0"
        ax1.text(w + 0.012, bar.get_y() + bar.get_height() / 2, f"{w:.2f}  ({cost_txt})", va="center", fontsize=8.3, color=NAVY, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(short_names, fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.22)
    ax1.set_xlabel("Wartość metryki (vs. 3-modelowa próba referencyjna, N = 600)")
    ax1.set_title("A. Jakość detekcji i koszt metod M1–M4", color=NAVY, pad=36, loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=3, frameon=False, fontsize=8.1, handlelength=1.4, columnspacing=0.9)

    # Right panel: Error rate (%) per party for M1, M2, M3, Winner M4
    compare_methods = [
        ("M1: TF-IDF + LogReg", "#94A3B8", "o"),
        ("M2: Semantic Sim (BGE-M3)", AMBER, "s"),
        ("M3: SetFit-API (few-shot BGE-M3)", TEAL, "^"),
        (winner_label, CRIMSON, "D"),
    ]
    x = np.arange(len(PARTY_ORDER))
    offsets = [-0.21, -0.07, 0.07, 0.21]
    for (mkey, col, marker), off in zip(compare_methods, offsets):
        if mkey not in rq1_det:
            continue
        pa = rq1_det[mkey]["party_audit"]["per_party"]
        errs = [pa[p]["err_rate_pct"] for p in PARTY_ORDER]
        lbl = mkey.split(":")[0] + ": " + mkey.split(":")[1].strip().split("(")[0].strip()
        chi_p = rq1_det[mkey]["party_audit"]["chi2_err_across_parties_p"]
        p_txt = "<0.001" if chi_p < 0.001 else f"={chi_p:.2f}"
        ax2.plot(x + off, errs, marker=marker, markersize=7.2, linewidth=1.6, color=col, label=f"{lbl} (p{p_txt})")

    ax2.set_xticks(x)
    ax2.set_xticklabels(PARTY_ORDER, rotation=18, ha="right", fontsize=9.2)
    ax2.set_ylabel("Odsetek błędów klasyfikacji ataku (%)")
    ax2.set_title("B. Rozkład błędów detekcji per partia (RQ1)", color=NAVY, pad=36, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_ylim(0, 38)
    ax2.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncol=2, frameon=False, fontsize=7.9, columnspacing=0.9)

    plt.tight_layout(w_pad=2.2)
    plt.savefig(FIG_DIR / "fig1_rq1_methods.png", bbox_inches="tight")
    plt.close()


def fig2_heatmap_party_topic(heat_df: pd.DataFrame, master: dict):
    piv = heat_df.pivot(index="party", columns="topic", values="atk_pct").loc[PARTY_ORDER, TOPIC_ORDER]
    piv_lo = heat_df.pivot(index="party", columns="topic", values="ci_lo").loc[PARTY_ORDER, TOPIC_ORDER]
    piv_hi = heat_df.pivot(index="party", columns="topic", values="ci_hi").loc[PARTY_ORDER, TOPIC_ORDER]

    fig, (ax, ax_diff) = plt.subplots(1, 2, figsize=(13.2, 5.5), gridspec_kw={"width_ratios": [3.2, 1.15]})

    vmin = max(0, np.floor(piv.values.min() / 5) * 5 - 3)
    vmax = min(100, np.ceil(piv.values.max() / 5) * 5 + 3)
    im = ax.imshow(piv.values, cmap="YlOrRd", aspect="auto", vmin=vmin, vmax=vmax)

    for i in range(len(PARTY_ORDER)):
        for j in range(len(TOPIC_ORDER)):
            val = piv.values[i, j]
            lo = piv_lo.values[i, j]
            hi = piv_hi.values[i, j]
            txt_col = "white" if val > (vmin + 0.62 * (vmax - vmin)) else "#0F172A"
            ax.text(j, i - 0.11, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=10.5, fontweight="bold")
            ax.text(j, i + 0.22, f"[{lo:.0f}–{hi:.0f}%]", ha="center", va="center", color=txt_col, fontsize=7.6, alpha=0.9)

    ax.set_xticks(np.arange(len(TOPIC_ORDER)))
    ax.set_xticklabels([TOPIC_PL[t] for t in TOPIC_ORDER], fontsize=9.8, fontweight="bold")
    ax.set_yticks(np.arange(len(PARTY_ORDER)))
    ax.set_yticklabels(PARTY_ORDER, fontsize=10, fontweight="bold")
    ax.set_title("Odsetek segmentów z atakiem na przeciwnika (partia × temat, 95% CI Wilsona)", color=NAVY, pad=12, loc="left")

    # Highlight Economy & Foreign Policy columns gently with frame
    for col_idx, edge_c in [(0, NAVY), (4, TEAL)]:
        rect = mpatches.Rectangle((col_idx - 0.5, -0.5), 1, len(PARTY_ORDER), fill=False, edgecolor=edge_c, linewidth=2.0)
        ax.add_patch(rect)

    cbar = plt.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    cbar.set_label("% segmentów z atakiem", fontsize=9)

    # Right panel: H1/H2 effect per party (Gospodarka - Polityka zagraniczna in pp with 95% CI)
    y = np.arange(len(PARTY_ORDER))
    diffs, err_lo, err_hi, cols = [], [], [], []
    for p in PARTY_ORDER:
        d = master["h2"]["per_party_h1"][p]
        diffs.append(d["diff_pp"])
        err_lo.append(d["diff_pp"] - d["ci_lo_pp"])
        err_hi.append(d["ci_hi_pp"] - d["diff_pp"])
        cols.append(CRIMSON if d["diff_pp"] > 0 else TEAL)

    ax_diff.axvline(0, color="#475569", linestyle="--", linewidth=1.1)
    ax_diff.barh(y, diffs, xerr=[err_lo, err_hi], color=cols, alpha=0.85, height=0.52, capsize=3.5, error_kw={"elinewidth": 1.3, "ecolor": "#0F172A"})
    for yi, dv, hi_e in zip(y, diffs, err_hi):
        offset = (hi_e + 1.1) if dv >= 0 else -(err_lo[yi] + 1.1)
        ha = "left" if dv >= 0 else "right"
        ax_diff.text(dv + (hi_e + 0.8 if dv >= 0 else -(err_lo[yi] + 0.8)), yi, f"{dv:+.1f} pp", va="center", ha=ha, fontsize=8.8, fontweight="bold", color="#0F172A")

    ax_diff.set_yticks(y)
    ax_diff.set_yticklabels(["" for _ in PARTY_ORDER])
    ax_diff.invert_yaxis()
    lim = max(abs(min(diffs) - max(err_lo)), abs(max(diffs) + max(err_hi))) + 12.5
    ax_diff.set_xlim(-lim, lim)
    ax_diff.set_xlabel("Δ = Gospodarka − Pol. zagr. (p.p.)")
    ax_diff.set_title("Efekt H1 / H2 per partia", color=NAVY, pad=12, loc="left")
    ax_diff.grid(axis="x", linestyle="--", alpha=0.35)
    ax_diff.spines["top"].set_visible(False)
    ax_diff.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=1.6)
    plt.savefig(FIG_DIR / "fig2_heatmap_party_topic.png", bbox_inches="tight")
    plt.close()


def _draw_one_network(ax, edges_df: pd.DataFrame, title: str, subtitle: str):
    # Clean fixed positions: 6 parties on an outer ring + 3 systemic/external targets cleanly placed
    pos = {
        "Rząd / PiS": (0.0, 1.05),
        "KO / PO": (0.98, 0.45),
        "KP-PSL": (0.98, -0.45),
        "Lewica": (0.28, -1.02),
        "Konfederacja": (-0.65, -0.92),
        "Kukiz'15": (-1.05, -0.15),
        "Poprzednie rządy": (-0.98, 0.72),
        "Opozycja ogólnie": (-0.42, 0.25),
        "UE / Zagranica": (0.0, -0.25),
        "Inne": (0.45, 0.05),
    }
    node_colors = {
        "Rząd / PiS": PARTY_COLORS["PiS"],
        "KO / PO": PARTY_COLORS["KO"],
        "KP-PSL": PARTY_COLORS["KP-PSL"],
        "Lewica": PARTY_COLORS["Lewica"],
        "Konfederacja": PARTY_COLORS["Konfederacja"],
        "Kukiz'15": PARTY_COLORS["Kukiz15"],
        "Poprzednie rządy": "#64748B",
        "Opozycja ogólnie": "#94A3B8",
        "UE / Zagranica": "#0284C7",
        "Inne": "#CBD5E1",
    }

    # Filter edges >= 8% of source party's attacks (and skip self-loops / Inne if small)
    sub = edges_df[(edges_df["share_of_source_pct"] >= 8.0) & (edges_df["source"] != edges_df["target"])].copy()

    # Keep only nodes that participate in >=1 shown edge
    active_nodes = set(sub["source"]).union(set(sub["target"]))
    # Compute incoming weighted volume for node sizing
    in_vol = sub.groupby("target")["share_of_source_pct"].sum().to_dict()

    # Draw edges first
    for _, row in sub.iterrows():
        s, t, pct = row["source"], row["target"], row["share_of_source_pct"]
        if s not in pos or t not in pos:
            continue
        x1, y1 = pos[s]
        x2, y2 = pos[t]
        lw = 1.0 + (pct / 20.0)
        alpha = min(0.92, 0.34 + pct / 110.0)
        col = node_colors.get(s, SLATE)
        rad = 0.15 if (s, t) < (t, s) else -0.15
        arrow = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=7.5,head_width=4.5",
            linewidth=lw,
            color=col,
            alpha=alpha,
            shrinkA=30,
            shrinkB=34,
            zorder=2,
        )
        ax.add_patch(arrow)

        # Label major edges (>= 22% share)
        if pct >= 22.0:
            mx = (x1 + x2) / 2
            my = (y1 + y2) / 2
            dx, dy = x2 - x1, y2 - y1
            nx, ny = -dy * rad * 0.56, dx * rad * 0.56
            ax.text(
                mx + nx,
                my + ny,
                f"{pct:.0f}%",
                fontsize=7.8,
                fontweight="bold",
                color=col,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#E2E8F0", lw=0.6, alpha=0.92),
                zorder=4,
            )

    # Draw crisp rounded pill nodes (guaranteed zero text clipping for Polish party/target names!)
    for node in active_nodes:
        if node not in pos:
            continue
        x, y = pos[node]
        is_party = node in {"Rząd / PiS", "KO / PO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz'15"}
        fc = node_colors.get(node, SLATE)
        tc = "white" if node != "Inne" else "#0F172A"
        ec = "#FFFFFF" if is_party else "#0F172A"
        lbl = node.replace(" / ", " /\n") if len(node) > 13 else node
        ax.text(
            x,
            y,
            lbl,
            ha="center",
            va="center",
            color=tc,
            fontsize=8.3 if is_party else 7.9,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.48" if is_party else "round,pad=0.40",
                fc=fc,
                ec=ec,
                lw=1.8 if is_party else 1.2,
            ),
            zorder=6,
        )

    ax.set_xlim(-1.46, 1.46)
    ax.set_ylim(-1.32, 1.34)
    ax.axis("off")
    ax.set_title(title, color=NAVY, fontsize=12.5, fontweight="bold", pad=4)
    ax.text(0, -1.28, subtitle, ha="center", va="center", fontsize=8.8, color=SLATE, style="italic")


def fig3_networks(edges_econ: pd.DataFrame, edges_fp: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2))
    _draw_one_network(
        ax1,
        edges_econ,
        "A. Gospodarka — sieć „kto kogo atakuje”",
        "Krawędzie ≥8% ataków partii; etykiety na kierunkach ≥22%",
    )
    _draw_one_network(
        ax2,
        edges_fp,
        "B. Polityka zagraniczna — sieć „kto kogo atakuje”",
        "Wyraźne przesunięcie celów na UE / Zagranicę i obóz rządzący",
    )
    plt.tight_layout(w_pad=0.8)
    plt.savefig(FIG_DIR / "fig3_networks_who_attacks_whom.png", bbox_inches="tight")
    plt.close()


def fig3b_targets_by_topic(master: dict):
    topics = ["gospodarka", "mieszkalnictwo", "zdrowie", "migracje", "polityka_zagraniczna", "obronnosc"]
    buckets = [
        ("Rząd obecny / PiS", ["rzad_obecny", "partia_pis"], "#1D4ED8"),
        ("KO / PO", ["partia_ko"], "#EA580C"),
        ("Poprzednie rządy", ["poprzednie_rzady"], "#64748B"),
        ("Opozycja ogólnie / inne partie", ["opozycja_ogolnie", "partia_lewica", "partia_psl", "partia_konfederacja", "partia_kukiz15"], "#F59E0B"),
        ("UE / Zagranica", ["ue_zagranica"], "#0284C7"),
        ("Inne instytucje", ["inne"], "#CBD5E1"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 4.7))
    y = np.arange(len(topics))
    left = np.zeros(len(topics))

    for b_lbl, keys, col in buckets:
        vals = []
        for tg in topics:
            sh = master["h3"]["target_by_topic"][tg]["shares_pct"]
            vals.append(sum(sh.get(k, 0.0) for k in keys))
        vals = np.array(vals)
        bars = ax.barh(y, vals, left=left, height=0.58, color=col, label=b_lbl, edgecolor="white", linewidth=0.7)
        for yi, v, l in zip(y, vals, left):
            if v >= 7.5:
                txt_col = "white" if col not in ("#CBD5E1", "#F59E0B") else "#0F172A"
                ax.text(l + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color=txt_col, fontsize=8.8, fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([TOPIC_PL[t] for t in topics], fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Udział kategorii celu w atakach danego tematu (% ważone)")
    v_stat = master["h3"]["cramers_v_all_topics"]
    chi2_val = master["h3"]["chi2_all_topics"]
    ax.set_title(f"H3: Rozkład celów ataku zależy od tematu (χ² = {chi2_val:,.0f}, Cramér's V = {v_stat:.3f}, p < 0,001)", color=NAVY, pad=10, loc="left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3b_targets_by_topic.png", bbox_inches="tight")
    plt.close()


def fig4_strategies_and_homelessness(topic_strats_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Left: Heatmap of all 7 strategies x 7 topics (including Homelessness!)
    t_order = TOPIC_ORDER + ["bezdomnosc"]
    s_keys = ["atk", "emo", "aut", "mko", "odw", "uni", "leg"]
    df_t = topic_strats_df.set_index("topic").loc[t_order]
    mat = df_t[[f"{k}_pct" for k in s_keys]].values

    im = ax1.imshow(mat, cmap="PuBuGn", aspect="auto", vmin=0, vmax=max(55, mat.max() + 2))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            tc = "white" if v > mat.max() * 0.6 else "#0F172A"
            ax1.text(j, i, f"{v:.1f}%", ha="center", va="center", color=tc, fontsize=8.8, fontweight="bold")

    ax1.set_xticks(np.arange(len(s_keys)))
    ax1.set_xticklabels([STRAT_PL[k].replace(" ", "\n", 1) for k in s_keys], fontsize=8.2)
    ax1.set_yticks(np.arange(len(t_order)))
    ax1.set_yticklabels([TOPIC_PL[t] for t in t_order], fontsize=9.2, fontweight="bold")
    ax1.set_title("A. Wszystkie 7 strategii wg tematu (pytanie pomocnicze)", color=NAVY, pad=10, loc="left")
    # Highlight Homelessness bottom row
    rect = mpatches.Rectangle((-0.5, len(t_order) - 1.5), len(s_keys), 1, fill=False, edgecolor=CRIMSON, linewidth=2.0)
    ax1.add_patch(rect)

    # Right: Homelessness case study profile vs Housing vs Economy vs Foreign Policy
    comp_topics = ["bezdomnosc", "mieszkalnictwo", "gospodarka", "polityka_zagraniczna"]
    comp_labels = ["Bezdomność\n(N=445)", "Mieszkalnictwo", "Gospodarka", "Polityka zagr."]
    comp_cols = [CRIMSON, AMBER, NAVY, TEAL]
    focus_strats = ["atk", "emo", "aut", "leg", "mko"]
    x = np.arange(len(focus_strats))
    w = 0.19
    for idx, (tg, lbl, col) in enumerate(zip(comp_topics, comp_labels, comp_cols)):
        vals = [df_t.loc[tg, f"{k}_pct"] for k in focus_strats]
        ax2.bar(x + (idx - 1.5) * w, vals, width=w, color=col, alpha=0.92, label=lbl)

    ax2.set_xticks(x)
    ax2.set_xticklabels(["Atak", "Emocje", "Autorytet", "Legitym.", "My vs Oni"], fontsize=9.2)
    ax2.set_ylabel("Odsetek segmentów (%)")
    ax2.set_title("B. Studium przypadku: Bezdomność vs inne tematy", color=NAVY, pad=10, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(FIG_DIR / "fig4_strategies_and_homelessness.png", bbox_inches="tight")
    plt.close()


def fig5_fightin_words(fw: dict):
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.8))
    axes = axes.flatten()
    for ax, party in zip(axes, PARTY_ORDER):
        items = fw.get(party, [])[:10]
        if not items:
            ax.axis("off")
            continue
        words = [x["word"] for x in items][::-1]
        zs = [x["z_score"] for x in items][::-1]
        col = PARTY_COLORS[party]
        y = np.arange(len(words))
        ax.hlines(y, 0, zs, color=col, alpha=0.55, linewidth=2.2)
        ax.scatter(zs, y, color=col, s=55, zorder=3)
        for yi, zv in zip(y, zs):
            ax.text(zv + max(zs) * 0.03, yi, f"{zv:.1f}", va="center", fontsize=8.2, color="#334155")
        ax.set_yticks(y)
        ax.set_yticklabels(words, fontsize=9.2, fontweight="bold")
        ax.set_xlim(0, max(zs) * 1.22)
        ax.set_title(f"{party}", color=col, fontsize=12, fontweight="bold", loc="left", pad=6)
        ax.grid(axis="x", linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlabel("Fightin' Words z-score (Monroe et al., 2008)", fontsize=8.2, color=SLATE)

    fig.suptitle("Słowa najbardziej charakterystyczne dla ataków poszczególnych partii", fontsize=14, fontweight="bold", color=NAVY, y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(FIG_DIR / "fig5_fightin_words.png", bbox_inches="tight")
    plt.close()


def fig6_h5_stability(master: dict):
    h5 = master["h5"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.15, 1.1]})

    labels = [
        r["method"]
        .replace("M1: TF-IDF + LogReg", "M1: TF-IDF + LogReg")
        .replace("M2: Semantic Sim (BGE-M3)", "M2: Podobieństwo sem.")
        .replace("M3: SetFit-API (few-shot)", "M3: SetFit-API (few-shot)")
        .replace("M3+: BGE-M3 Probe (5-fold)", "M3+: BGE-M3 Probe")
        .replace("M4a: Qwen 3.7 Flash", "M4a: Qwen 3.7 Flash")
        .replace("M4b: DeepSeek V4.1 Flash", "M4b: DeepSeek V4.1 Flash")
        for r in h5
    ]
    y = np.arange(len(h5))

    # Left: Forest plot of H1 effect (base vs extended w/ Defense)
    ax1.axvline(0, color="#475569", linestyle="--", linewidth=1.2)
    for i, r in enumerate(h5):
        is_m4b = "M4b" in r["method"]
        is_m4a = "M4a" in r["method"]
        dot_c = CRIMSON if is_m4b else ("#9333EA" if is_m4a else NAVY)
        # Base
        ax1.errorbar(
            r["diff_pp"],
            i - 0.14,
            xerr=[[r["diff_pp"] - r["ci_lo_pp"]], [r["ci_hi_pp"] - r["diff_pp"]]],
            fmt="o",
            color=dot_c,
            markersize=8,
            capsize=4,
            elinewidth=2.0,
            label="Gospodarka − Pol. zagr. (bazowy)" if i == 0 else None,
        )
        # Extended (+ Defense)
        ax1.errorbar(
            r["ext_diff_pp"],
            i + 0.14,
            xerr=[[r["ext_diff_pp"] - r["ext_ci_lo_pp"]], [r["ext_ci_hi_pp"] - r["ext_diff_pp"]]],
            fmt="s",
            color=TEAL,
            markersize=7,
            capsize=4,
            elinewidth=1.8,
            alpha=0.9,
            label="Gospodarka − (Pol. zagr. + Obronność)" if i == 0 else None,
        )
        ax1.text(
            max(r["ci_hi_pp"], r["ext_ci_hi_pp"]) + 0.8,
            i - 0.02,
            f"{r['diff_pp']:+.1f} pp (OR={r['odds_ratio']:.2f})",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=dot_c if (is_m4a or is_m4b) else "#0F172A",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3, fontweight="bold")
    ax1.invert_yaxis()
    all_x = [r["ci_lo_pp"] for r in h5] + [r["ci_hi_pp"] for r in h5] + [r["ext_ci_lo_pp"] for r in h5] + [r["ext_ci_hi_pp"] for r in h5]
    ax1.set_xlim(min(-2, min(all_x) - 2.5), max(all_x) + 12.5)
    ax1.set_xlabel("Efekt H1: Δ odsetka ataków (p.p., z 95% CI, N = 29 646)")
    ax1.set_title("A. Stabilność głównego wniosku H1 (M1–M4)", color=NAVY, pad=24, loc="left")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.005), ncol=2, frameon=False, fontsize=8.2, columnspacing=0.9)

    # Right: Per-party H1 diff across M1, M2, M3, M4a, M4b
    show_methods = [r for r in h5 if not r["method"].startswith("M3+")]
    m_cols = ["#94A3B8", AMBER, TEAL, "#9333EA", CRIMSON][: len(show_methods)]
    m_marks = ["o", "s", "^", "P", "D"][: len(show_methods)]
    x = np.arange(len(PARTY_ORDER))
    ax2.axhline(0, color="#475569", linestyle="--", linewidth=1.1)
    for r, col, mk in zip(show_methods, m_cols, m_marks):
        vals = [r["per_party_diff_pp"][p] for p in PARTY_ORDER]
        short = r["method"].split(":")[0] + ": " + r["method"].split(":")[1].strip().split("(")[0].strip()
        ax2.plot(x, vals, marker=mk, markersize=7.5, linewidth=2.0, color=col, label=short)

    ax2.set_xticks(x)
    ax2.set_xticklabels(PARTY_ORDER, rotation=18, ha="right", fontsize=9.5, fontweight="bold")
    ax2.set_ylabel("Δ = Gospodarka − Pol. zagr. (p.p.)")
    ax2.set_title("B. Zgodność metod na poziomie poszczególnych partii (H2)", color=NAVY, pad=10, loc="left")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.4)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(FIG_DIR / "fig6_h5_stability.png", bbox_inches="tight")
    plt.close()


def fig7_yearly_trends(yearly_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    styles = [
        ("gospodarka", "Gospodarka", CRIMSON, "o", 2.5),
        ("polityka_zagraniczna", "Polityka zagraniczna", TEAL, "s", 2.3),
        ("zdrowie", "Zdrowie", "#7C3AED", "^", 1.8),
        ("migracje", "Migracje", AMBER, "D", 1.8),
    ]
    for tg, lbl, col, mk, lw in styles:
        sub = yearly_df[yearly_df["topic"] == tg].sort_values("year")
        ax.plot(sub["year"], sub["atk_pct"], marker=mk, linewidth=lw, markersize=6.5, color=col, label=lbl)
        if tg in ("gospodarka", "polityka_zagraniczna"):
            ax.fill_between(sub["year"], sub["lo"], sub["hi"], color=col, alpha=0.12)

    ax.set_ylim(0, 74)
    ax.axvline(2019, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.text(2019.06, 71, "Wybory 2019", fontsize=8.3, color=SLATE, va="top")
    ax.axvline(2020, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.text(2020.06, 65, "COVID-19", fontsize=8.3, color=SLATE, va="top")
    ax.axvline(2021, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.text(2021.05, 71, "Szczyt: KPO /\ngranica (61,1%)", fontsize=8.2, color=TEAL, fontweight="bold", va="top")
    ax.axvline(2022, color="#94A3B8", linestyle=":", linewidth=1.1)
    ax.text(2021.93, 18, "2022: Wojna\n(PZ ↓ 49,6%)\n+ Inflacja\n(Gosp. ↑ 54,3%)", fontsize=8.0, color=CRIMSON, fontweight="bold", va="bottom", ha="right",
            bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec="#FECACA", alpha=0.92))

    ax.set_xlabel("Rok")
    ax.set_ylabel("Odsetek segmentów z atakiem (% ważone)")
    ax.set_title("Dynamika ataków parlamentarnych w czasie (ParlaMint-PL 5.0, 2015–2022)", color=NAVY, pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0", ncol=4, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_yearly_trends.png", bbox_inches="tight")
    plt.close()


def main():
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    rq1_det = json.loads((DATA_DIR / "rq1_detailed.json").read_text())
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    m4_stats = json.loads((DATA_DIR / "m4_corpus_stats.json").read_text())
    heat_df = pd.read_csv(OUT_DIR / "rq2_party_topic_attacks.csv")
    topic_strats_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv")
    edges_econ = pd.read_csv(OUT_DIR / "rq3_edges_gospodarka.csv")
    edges_fp = pd.read_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv")
    fw = json.loads((OUT_DIR / "fightin_words_per_party.json").read_text())
    yearly_df = pd.read_csv(OUT_DIR / "rq2_yearly_trends.csv")

    # Find matching winner label in rq1_det
    win_slug = m4_stats["slug"]
    winner_label = next((k for k, v in rq1_det.items() if (v.get("extra") or {}).get("slug") == win_slug), "M4c: Gemini 2.5 Flash-Lite")

    print("Generating all figures into figures/ ...")
    fig1_rq1_methods(rq1_df, rq1_det, winner_label)
    fig2_heatmap_party_topic(heat_df, master)
    fig3_networks(edges_econ, edges_fp)
    fig3b_targets_by_topic(master)
    fig4_strategies_and_homelessness(topic_strats_df)
    fig5_fightin_words(fw)
    fig6_h5_stability(master)
    fig7_yearly_trends(yearly_df)
    print("All 8 publication-grade figures generated successfully!")


if __name__ == "__main__":
    main()
