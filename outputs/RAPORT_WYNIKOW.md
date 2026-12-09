# Raport wyników: Kto, kogo atakuje? (ParlaMint-PL 5.0, 2015–2022)

**Zakres:** RQ1, RQ2, RQ3, H1, H2, H3, H5 (bez RQ4 — programów wyborczych).  
**Modele:** 100% zewnętrzne API OpenRouter (zero lokalnego GPU).  
**Łączny koszt API OpenRouter:** **$2.31** (z budżetu $10,00).

---

## 1. Dane i próbkowanie
- Korpus ParlaMint-PL 5.0 (Sejm + Senat, 2015–2022): **122,443** wypowiedzi nie-marszałkowskich → **633,675** segmentów (`<seg>`).
- Populacja docelowa (6 klubów × 6 grup CAP, ≥15 słów): **114,594** segmentów.
- Próba warstwowa z wagami Horvitza–Thompsona: **29,646** segmentów + **100% spisu bezdomności (445 segmentów)** = **30,056** segmentów oznakowanych przez M1–M4.
- Próba referencyjna (N = 600): 3-rodzinowy *silver standard* (`claude-haiku-5.5` + `gpt-4.1-mini` + tie-breaker `gemini-3-flash-preview`), rozłączny z ocenianymi modelami budżetowymi M4.

## 2. RQ1 — Porównanie metod (N = 600)

| method                            |   atk_f1 |   atk_kappa |   macro_f1_7strat |   atk_bias_pp |   party_err_range_pp |   party_chi2_p |   cost_per_10k_usd |
|:----------------------------------|---------:|------------:|------------------:|--------------:|---------------------:|---------------:|-------------------:|
| M1: TF-IDF + LogReg               |   0.7092 |      0.4517 |            0.3673 |          2.67 |                12.24 |         0.2677 |             0      |
| M2: Semantic Sim (BGE-M3)         |   0.7608 |      0.5103 |            0.4538 |         12.5  |                 8.16 |         0.7915 |             0.0127 |
| M3: SetFit-API (few-shot BGE-M3)  |   0.7231 |      0.4756 |            0.4579 |          3.17 |                 9.05 |         0.7254 |             0.0127 |
| M3+: BGE-M3 Linear Probe (5-fold) |   0.8042 |      0.6293 |            0.5123 |          3.17 |                 5.32 |         0.8858 |             0.0127 |
| M4a: Qwen 3.7 Flash               |   0.8837 |      0.7966 |            0.6484 |         -5.33 |                12.53 |         0.0554 |             0.1827 |
| M4b: DeepSeek V4.1 Flash          |   0.9217 |      0.8556 |            0.7198 |          0.17 |                14.41 |         0.0006 |             0.4646 |
| M4c: Gemini 2.5 Flash-Lite        |   0.7949 |      0.6699 |            0.534  |        -13.33 |                17.88 |         0.0139 |             0.5583 |
| M4d: GPT-4o-mini                  |   0.7966 |      0.6703 |            0.5461 |        -12.67 |                16.08 |         0.0077 |             0.6943 |

## 3. RQ2 / H1 i H2 — Częstość ataków wg tematu i partii
- **H1 (bazowy, ważony):** Gospodarka **43.3%** vs Polityka zagraniczna **47.67%** → **Δ = -4.37 p.p.** (95% CI [-6.70; -2.03], p = 2.46e-04, OR = 0.838). **Hipoteza H1 odrzucona (efekt istotny w przeciwnym kierunku).**
- **H1 (+ Obronność, ważony):** Gospodarka **43.3%** vs PZ+Obronność **46.03%** → **Δ = -2.73 p.p.** (p = 0.0084).
- **H1 (zweryfikowany temat segmentu CAP):** Δ = **-5.85 p.p.** (p = 8.68e-05).
- **H1 (agregacja na poziomie wypowiedzi):** Δ = **-8.47 p.p.** (p = 9.17e-08).
- **H1 (regresja logistyczna z kontrolą partii/roku/izby i klastrem `utt_id`):** OR(`is_econ`) = **0.746** (p = 7.30e-07).
- **H2 (interakcja `partia × temat`):** LR χ² = **38.09** (df=5, p=3.61e-07) dla 2 tematów; LR χ² = **239.19** (df=25, p=7.27e-37) dla wszystkich 6 tematów. **Potwierdzona.**

### Odsetek segmentów z atakiem (%) — Partia × Temat

| party        |   gospodarka |   mieszkalnictwo |   migracje |   obronnosc |   polityka_zagraniczna |   zdrowie |
|:-------------|-------------:|-----------------:|-----------:|------------:|-----------------------:|----------:|
| KO           |         56.7 |             48.5 |       43   |        62.3 |                   61.5 |      55.6 |
| KP-PSL       |         41.7 |             36.2 |       20.4 |        60.1 |                   54.6 |      50.2 |
| Konfederacja |         76.2 |             74.4 |       68.2 |        67.2 |                   79.2 |      77.5 |
| Kukiz15      |         55.8 |             46   |       25.5 |        44.1 |                   53.5 |      46.1 |
| Lewica       |         62.5 |             55.6 |       47.2 |        47.8 |                   58.9 |      60.6 |
| PiS          |         24   |             18.9 |       23.4 |        28.8 |                   34.1 |      22   |

### Wszystkie 7 strategii wg tematu (+ Bezdomność N = 445)

| topic                |    n |   atk_pct |   emo_pct |   aut_pct |   mko_pct |   odw_pct |   uni_pct |   leg_pct |
|:---------------------|-----:|----------:|----------:|----------:|----------:|----------:|----------:|----------:|
| gospodarka           | 7500 |     43.3  |     21.36 |     28.51 |     15.33 |      6.07 |      2.54 |     31.14 |
| zdrowie              | 5924 |     41.6  |     27.59 |     26.63 |     11.96 |      4.59 |      2.12 |     29.87 |
| mieszkalnictwo       | 3519 |     34.65 |     18.95 |     21.22 |     10.93 |      4.2  |      1.55 |     33.24 |
| migracje             | 3626 |     32.37 |     28.68 |     20.47 |     15.25 |      6.25 |      1.73 |     41.04 |
| polityka_zagraniczna | 5108 |     47.67 |     30.08 |     21.87 |     21.48 |      5.11 |      2.79 |     34.15 |
| obronnosc            | 3969 |     43.27 |     28.91 |     21.89 |     14.81 |      5.96 |      2.31 |     32.88 |
| bezdomnosc           |  445 |     24.72 |     27.87 |     28.76 |      8.31 |      2.92 |      2.47 |     43.37 |

## 4. RQ3 / H3 — Kto kogo atakuje
- Test χ² zależności `cel_ataku × temat` (wszystkie 6 tematów): **χ² = 1793.98**, Cramér's V = **0.158**, p < 10⁻³⁰⁰. **Potwierdzona.**
- Gospodarka vs Polityka zagraniczna: **χ² = 660.66**, Cramér's V = **0.3127**, p = 1.74e-135.
- Udział celu `UE / Zagranica`: Gospodarka **1.74%** vs Polityka zagraniczna **16.7%** vs Migracje **15.92%**.

## 5. Fightin' Words (Top 10 słów ataku per partia, Monroe et al. 2008)

- **PiS:** `platformy` (12.7), `obywatelskiej` (12.2), `psl` (9.1), `opozycji` (8.7), `tusk` (7.2), `rządów` (7.2), `europejska` (6.7), `państw` (6.6), `członkowskich` (6.5), `senatorze` (6.5)
- **KO:** `mieszkanie` (8.6), `pis` (8.4), `uchodźców` (8.3), `program` (7.6), `mieszkań` (7.1), `programu` (6.8), `ministra` (6.6), `nieruchomości` (6.4), `senatora` (6.2), `obrony` (5.7)
- **KP-PSL:** `macierewicz` (9.2), `rolników` (6.2), `pis` (5.9), `prezydenta` (5.7), `rolnictwa` (5.5), `bogu` (5.4), `demokratów` (5.4), `radzieckiego` (5.3), `europejskich` (5.2), `historii` (5.2)
- **Lewica:** `zdrowia` (11.5), `polek` (10.8), `pandemii` (10.3), `szpitale` (9.9), `pracowników` (8.4), `pracownicy` (8.4), `granicy` (8.2), `covid` (8.0), `odbudowy` (7.9), `pracy` (7.8)
- **Konfederacja:** `podatki` (11.3), `podatków` (10.9), `podatek` (9.5), `ludzie` (8.7), `zus` (7.2), `imigrantów` (7.1), `momencie` (6.9), `uwagę` (6.9), `suwerenności` (6.8), `pretekstem` (6.7)
- **Kukiz15:** `vat` (13.7), `podatku` (8.9), `podatków` (8.8), `wolną` (7.6), `przedsiębiorców` (7.5), `podatki` (7.3), `podatek` (7.0), `spółdzielni` (6.9), `podwyższenie` (6.6), `rocznie` (6.5)

## 6. H5 — Stabilność wniosku H1 względem metody (N = 29 646)

| method                     |   econ_pct |   fp_pct |   diff_pp |   ci_lo_pp |   ci_hi_pp |   odds_ratio |     p_value |   spearman_party_vs_m4 |
|:---------------------------|-----------:|---------:|----------:|-----------:|-----------:|-------------:|------------:|-----------------------:|
| M1: TF-IDF + LogReg        |      45.97 |    49.83 |     -3.86 |      -6.21 |      -1.52 |        0.857 | 0.00123042  |                  0.829 |
| M2: Semantic Sim (BGE-M3)  |      53.05 |    64.5  |    -11.45 |     -13.75 |      -9.16 |        0.622 | 0           |                  0.829 |
| M3: SetFit-API (few-shot)  |      46.28 |    53.47 |     -7.19 |      -9.53 |      -4.85 |        0.75  | 1.77121e-09 |                  0.943 |
| M3+: BGE-M3 Probe (5-fold) |      45.67 |    49.12 |     -3.45 |      -5.79 |      -1.11 |        0.871 | 0.00392023  |                  0.943 |
| M4a: Qwen 3.7 Flash        |      37.62 |    41.02 |     -3.4  |      -5.69 |      -1.11 |        0.867 | 0.0036439   |                  1     |
| M4b: DeepSeek V4.1 Flash   |      43.3  |    47.67 |     -4.37 |      -6.7  |      -2.03 |        0.838 | 0.000245759 |                  1     |

- Zgodność dwóch niezależnych modeli LLM na N = 29,646 segmentach (`DeepSeek V4.1 Flash` vs `Qwen 3.7 Flash`): **89.17% zgody, Cohen's κ = 0.7824**.