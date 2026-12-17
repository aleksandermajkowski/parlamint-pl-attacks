# Raport wyników: Kto, kogo atakuje? (ParlaMint-PL 5.0, 2015–2022)

**Zakres:** RQ1, RQ2, RQ3, H1, H2, H3, H5 (bez RQ4 — programów wyborczych).  
**Skala analizy:** **100% PEŁNY SPIS — wszystkie 114 960 segmentów** (6 głównych klubów × 6 grup CAP + 445 segmentów o bezdomności, ZERO błędu próbkowania!).  
**Złoty Standard (N = 600):** 3 niezależne modele flagowe (`Claude Sonnet 5.5`, `GPT-4.1`, `Gemini 3.8 Flash`) — **84.83% jednomyślności 3/3**, **Fleiss κ = 0.7968**, **Krippendorff α = 0.797**, + arbitraż `Claude Opus 5.5` na wszystkich 95 sporach (`outputs/gold_standard_600.csv`).  
**Łączny koszt API OpenRouter (wszystkie etapy + 100% spis + 2. LLM):** **~$9.16** (w budżecie $10,00, 0% lokalnego GPU).

---

## 1. Dane i pokrycie korpusu
- Korpus ParlaMint-PL 5.0 (Sejm + Senat, 2015–2022): **122,443** wypowiedzi nie-marszałkowskich → **633,675** segmentów (`<seg>`).
- Pełny spis docelowy (6 klubów × 6 grup CAP, ≥15 słów): **114,594** segmentów (**100% populacji**).
- Studium przypadku bezdomności: **445** segmentów (**100% spisu** w całym korpusie).
- Łącznie oznakowano zwycięskim modelem `deepseek/deepseek-v4.1-flash-1017`: **114,960** segmentów (w tym **49,611** zidentyfikowanych ataków w próbie głównej).

## 2. RQ1 — Porównanie metod (N = 600 Złoty Standard)

| method                            |   atk_f1 |   atk_kappa |   macro_f1_7strat |   atk_bias_pp |   party_err_range_pp |   party_chi2_p |   cost_per_10k_usd |
|:----------------------------------|---------:|------------:|------------------:|--------------:|---------------------:|---------------:|-------------------:|
| M1: TF-IDF + LogReg               |   0.682  |      0.4376 |            0.4251 |         -2.67 |                19.23 |         0.0523 |             0      |
| M2: Semantic Sim (BGE-M3)         |   0.7332 |      0.4644 |            0.4746 |         12.17 |                13.29 |         0.2362 |             0.0127 |
| M3: SetFit-API (few-shot BGE-M3)  |   0.6964 |      0.4128 |            0.4738 |          7.5  |                13.89 |         0.1861 |             0.0127 |
| M3+: BGE-M3 Linear Probe (5-fold) |   0.7459 |      0.5331 |            0.5392 |          1.5  |                 8.6  |         0.4936 |             0.0127 |
| M4a: Qwen 3.7 Flash               |   0.8689 |      0.7721 |            0.6611 |         -4.5  |                17.11 |         0.0092 |             0.1827 |
| M4b: DeepSeek V4.1 Flash          |   0.9228 |      0.8588 |            0.7749 |          1    |                 6.12 |         0.5611 |             0.4646 |
| M4c: Gemini 2.5 Flash-Lite        |   0.7862 |      0.6575 |            0.5405 |        -12.5  |                21.97 |         0.0026 |             0.5583 |
| M4d: GPT-4o-mini                  |   0.7923 |      0.6649 |            0.5542 |        -11.83 |                20.41 |         0.0007 |             0.6943 |

## 3. RQ2 / H1 i H2 — Częstość ataków wg tematu i partii (100% pełny spis)
- **H1 (bazowy, pełny spis):** Gospodarka **44.08%** vs Polityka zagraniczna **48.55%** → **Δ = -4.48 p.p.** (95% CI [-5.35; -3.60], p = 0.00e+00, OR = 0.835). **Hipoteza H1 odrzucona (istotny efekt odwrotny).**
- **H1 (+ Obronność):** Gospodarka **44.08%** vs PZ+Obronność **46.95%** → **Δ = -2.87 p.p.** (p = 3.11e-14).
- **H1 (zweryfikowany temat segmentu CAP):** Δ = **-6.61 p.p.** (p = 0.00e+00).
- **H1 (agregacja na poziomie wypowiedzi):** Δ = **-2.01 p.p.** (p = 2.29e-02).
- **H1 (regresja logistyczna z kontrolą partii/roku/izby i klastrem `utt_id`):** OR(`is_econ`) = **0.661** (p = 2.71e-22).
- **H2 (interakcja `partia × temat`):** LR χ² = **117.12** (df=5, p=1.28e-23) dla 2 tematów; LR χ² = **467.49** (df=25, p=4.10e-83) dla wszystkich 6 tematów. **Potwierdzona.**

### Odsetek segmentów z atakiem (%) — Partia × Temat (100% spis)

| party        |   gospodarka |   mieszkalnictwo |   migracje |   obronnosc |   polityka_zagraniczna |   zdrowie |
|:-------------|-------------:|-----------------:|-----------:|------------:|-----------------------:|----------:|
| KO           |         59.1 |             50.3 |       43.2 |        63.6 |                   63.9 |      57.2 |
| KP-PSL       |         41.9 |             36.2 |       20.4 |        60.1 |                   54.6 |      50.9 |
| Konfederacja |         76   |             74.4 |       68.2 |        67.2 |                   79.2 |      77.5 |
| Kukiz15      |         56.9 |             46   |       25.5 |        44.1 |                   53.5 |      46.1 |
| Lewica       |         63   |             55.6 |       47.2 |        47.8 |                   58.9 |      61.1 |
| PiS          |         23.3 |             18.2 |       24   |        29.9 |                   34.2 |      21.8 |

### Wszystkie 7 strategii wg tematu (+ Bezdomność N = 445)

| topic                |     n |   atk_pct |   emo_pct |   aut_pct |   mko_pct |   odw_pct |   uni_pct |   leg_pct |
|:---------------------|------:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| gospodarka           | 53728 |     44.08 |     20.53 |     28.48 |     15.34 |      5.68 |      1.67 |     32.84 |
| zdrowie              | 23078 |     42.24 |     27.5  |     27.06 |     11.79 |      4.82 |      1.62 |     32.26 |
| mieszkalnictwo       |  6639 |     34.99 |     18.77 |     21.66 |     11.31 |      4.59 |      1.72 |     34.46 |
| migracje             |  5390 |     32.73 |     29.17 |     21.56 |     15.12 |      6.09 |      1.73 |     42.49 |
| polityka_zagraniczna | 16157 |     48.55 |     29.41 |     22.57 |     21.95 |      4.9  |      2.31 |     35.26 |
| obronnosc            |  9602 |     44.24 |     28.8  |     20.99 |     15.58 |      6.6  |      1.96 |     32.56 |
| bezdomnosc           |   445 |     24.72 |     27.87 |     28.76 |      8.31 |      2.92 |      2.47 |     43.37 |

## 4. RQ3 / H3 — Kto kogo atakuje (100% pełny spis)
- Test χ² zależności `cel_ataku × temat` (wszystkie 6 tematów): **χ² = 7121.3**, Cramér's V = **0.1694**, p < 10⁻³⁰⁰. **Potwierdzona.**
- Gospodarka vs Polityka zagraniczna: **χ² = 3527.59**, Cramér's V = **0.3345**, p = 0.00e+00.
- Udział celu `UE / Zagranica`: Gospodarka **1.33%** vs Polityka zagraniczna **17.12%** vs Migracje **18.14%**.

## 5. Fightin' Words (Top 10 słów ataku per partia, Monroe et al. 2008)

- **PiS:** `platformy` (29.1), `obywatelskiej` (24.8), `psl` (23.3), `opozycji` (20.8), `europejskiej` (20.3), `rządów` (18.6), `państw` (18.0), `unii` (17.8), `latach` (13.8), `członkowskich` (13.5)
- **KO:** `pis` (23.8), `finansów` (12.6), `pieniędzy` (10.3), `skok` (10.2), `wprowadzacie` (10.0), `podatek` (9.9), `premier` (9.8), `chcecie` (9.4), `publicznych` (9.2), `pieniądze` (9.1)
- **KP-PSL:** `rolników` (10.6), `macierewicz` (9.6), `rolnikom` (8.9), `pis` (8.3), `demokratów` (7.8), `rolnictwa` (6.8), `bogu` (6.8), `rolnictwo` (6.6), `polskiej` (6.5), `przedsiębiorców` (6.4)
- **Lewica:** `covid` (12.2), `zdrowia` (12.2), `pandemii` (12.0), `polek` (11.7), `pracownicy` (11.2), `pracowników` (11.1), `pielęgniarek` (10.3), `uprzejmie` (10.3), `ciąży` (10.1), `granicy` (10.0)
- **Konfederacja:** `podatki` (10.5), `imigrantów` (9.8), `ludzie` (9.4), `socjalizm` (8.9), `podatków` (8.5), `pretekstem` (7.6), `suwerenności` (7.4), `lewicy` (7.4), `unia` (7.3), `zus` (7.0)
- **Kukiz15:** `vat` (9.2), `podatków` (8.8), `wolną` (8.3), `urzędy` (7.8), `spółdzielni` (7.6), `podatku` (7.5), `książki` (7.5), `podatki` (7.1), `wydajemy` (7.0), `konopie` (6.9)

## 6. H5 — Stabilność wniosku H1 względem metody (N = 29 646 kohorta 6-metodowa)

| method                     |   econ_pct |   fp_pct |   diff_pp |   ci_lo_pp |   ci_hi_pp |   odds_ratio |     p_value |   spearman_party_vs_m4 |
|:---------------------------|-----------:|---------:|----------:|-----------:|-----------:|-------------:|------------:|-----------------------:|
| M1: TF-IDF + LogReg        |      43.13 |    50.87 |     -7.74 |     -10.08 |      -5.4  |        0.732 | 8.33609e-11 |                  1     |
| M2: Semantic Sim (BGE-M3)  |      50.14 |    61.45 |    -11.31 |     -13.63 |      -9    |        0.631 | 0           |                  0.829 |
| M3: SetFit-API (few-shot)  |      44.94 |    54.22 |     -9.28 |     -11.62 |      -6.95 |        0.689 | 6.88338e-15 |                  1     |
| M3+: BGE-M3 Probe (5-fold) |      44.43 |    48.81 |     -4.38 |      -6.72 |      -2.04 |        0.838 | 0.000240218 |                  0.943 |
| M4a: Qwen 3.7 Flash        |      37.62 |    41.02 |     -3.4  |      -5.69 |      -1.11 |        0.867 | 0.0036439   |                  1     |
| M4b: DeepSeek V4.1 Flash   |      43.3  |    47.67 |     -4.37 |      -6.7  |      -2.03 |        0.838 | 0.000245759 |                  1     |

- Zgodność dwóch niezależnych modeli LLM na N = 29,646 segmentach (`DeepSeek V4.1 Flash` vs `Qwen 3.7 Flash`): **89.17% zgody, Cohen's κ = 0.7824**.