# Kto, kogo atakuje? — Strategie komunikacyjne w ParlaMint-PL 5.0 (2015–2022)

**Pełny spis 100% debat Sejmu i Senatu RP (114 960 akapitów) · 3-flagowy Złoty Standard + arbitraż Opus 5.5 (N = 600, Fleiss κ = 0,80) · 8 metod NLP.**  
**Autorzy projektu:** Kamil Krzemiński, Aleksander Majkowski

| Artefakt | Opis |
|---|---|
| **[`presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf`](presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf)** | **Prezentacja (16 slajdów, 16:9)** — czysta wizualnie, 1 duży wykres / slajd |
| **[`presentation/Skrypt_Prezentacji_Kamil_Aleksander.pdf`](presentation/Skrypt_Prezentacji_Kamil_Aleksander.pdf)** | **Skrypt mówiony PDF do druku** (podział Kamil / Aleksander, ~11 min + 8 odpowiedzi Q&A) |
| **[`presentation/TEKST_PREZENTACJI.md`](presentation/TEKST_PREZENTACJI.md)** | Pełny tekst prezentacji + Q&A w Markdown |
| **[`outputs/RAPORT_WYNIKOW.md`](outputs/RAPORT_WYNIKOW.md)** | Szczegółowy raport statystyczny ze wszystkimi tabelami |
| **[`outputs/gold_standard_600.csv`](outputs/gold_standard_600.csv)** | **Złoty Standard (N = 600)** — 3 modele flagowe + arbitraż Claude Opus 5.5 z uzasadnieniami |
| **[`outputs/parlamint_pl_annotated_dataset.csv.gz`](outputs/parlamint_pl_annotated_dataset.csv.gz)** | **100% pełny spis 114 960 oznakowanych segmentów** (7 strategii + cel + podmiot + temat) |
| **[`outputs/wytyczne_anotacji.md`](outputs/wytyczne_anotacji.md)** & **[`outputs/annotator.html`](outputs/annotator.html)** | Codebook definicji + lokalny web-anotator ze skrótami klawiszowymi |

---

## Najważniejsze wyniki (100% spis 114 960 segmentów, bez RQ4)

| Hipoteza | Werdykt | Kluczowy dowód empiryczny |
|---|---|---|
| **H1** (Gospodarka > Pol. zagr.) | **Odrzucona (efekt odwrotny!)** | Polityka zagraniczna **48,6%** > Gospodarka **44,1%** (**Δ = −4,5 p.p.**, z = −10,0, p < 10⁻²², OR klastrowany = **0,66**). Stabilne po dodaniu obronności (−2,9 p.p.), po weryfikacji segmentu CAP (−6,6 p.p.) i na poziomie całych wypowiedzi (−2,0 p.p.). Trend odwraca się dopiero w 2022 r. (wojna + inflacja). |
| **H2** (Interakcja `partia × temat`) | **Potwierdzona** | **LR χ² = 467,5 (p < 10⁻⁸²)**. Rządzący PiS atakuje 2–3× rzadziej (18–34%), ale eskaluje w PZ (+10,9 p.p.); KP-PSL +12,7 p.p.; Konfederacja najwyżej w każdym temacie (67–79%); Lewica jako jedyna częściej atakuje w gospodarce (63,0% vs 58,9%). |
| **H3** (Cel ataku zależy od tematu) | **Potwierdzona** | **χ² = 7 121, Cramér's V = 0,334** (Gosp. vs PZ, p < 10⁻³⁰⁰). Cel *UE / Zagranica* skacze z **1,3%** w gospodarce do **17,1%** w polityce zagranicznej (u PiS **36%**, u Konfederacji **24%**) i **18,1%** w migracjach. |
| **H5** (Stabilność H1 wg metody) | **Kierunek tak, skala nie** | **6/6 metod** (M1 TF-IDF, M2 BGE-M3 Sim, M3 SetFit-API, M3+ Probe, M4a Qwen 3.7, M4b DeepSeek V4.1) na tych samych 29 646 segmentach zgodnie odrzuca H1 (p < 0,004). Jednak M2 zawyża skalę ~2,6× (−11,3 vs −4,4 p.p.), a M1–M3 zawyżają ataki PiS o +7 do +22 p.p. |

---

## Podgląd kluczowych wykresów (300 DPI)

![RQ1 Bias partyjny metod](figures/v2_02_rq1_party_bias.png)

![Mapa cieplna ataków partia x temat](figures/v2_05_heatmap_clean.png)

![Sieci kto kogo atakuje](figures/v2_09_networks.png)

![H5 Stabilność metod](figures/v2_12_h5_forest.png)

---

## Koszt i architektura (100% zewnętrzne API OpenRouter, 0% lokalnego GPU)

- **Złoty Standard (N = 600):** `anthropic/claude-sonnet-5.5` + `openai/gpt-4.1` + `google/gemini-3.8-flash` (84,8% jednomyślności 3/3, **Fleiss κ = 0,80**, **Krippendorff α = 0,80**) + arbitraż `anthropic/claude-opus-5.5` na wszystkich 95 sporach.
- **Zwycięzca RQ1:** `deepseek/deepseek-v4.1-flash-1017` — **F1 = 0,923, κ = 0,859, Macro-F1 (7 strategii) = 0,775**, brak stronniczości między partiami (χ² p = 0,56).
- **Łączny koszt całego projektu na OpenRouter** (Złoty Standard 4 modeli flagowych + benchmark 4 budżetowych LLM-ów + embeddingi `baai/bge-m3` 30 tys. + kontrolny przebieg `qwen/qwen3.7-flash` 30 tys. + **100% pełny spis 114 960 segmentów** w `DeepSeek V4.1 Flash`): **$9,12** z limitu $10,00.
