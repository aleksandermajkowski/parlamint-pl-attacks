# Kto, kogo atakuje? — Strategie komunikacyjne w ParlaMint-PL 5.0 (2015–2022)

**Wykrywanie strategii komunikacyjnych polskich polityków w debatach parlamentarnych Sejmu i Senatu RP (ParlaMint-PL 5.0, 2015–2022).**  
**Autorzy koncepcji projektu:** Kamil Krzemiński, Aleksander Majkowski

> **Prezentacja PDF (14 slajdów, 16:9):** [`presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf`](presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf)  
> **Pełny raport z tabelami i testami:** [`outputs/RAPORT_WYNIKOW.md`](outputs/RAPORT_WYNIKOW.md)  
> **Oznaczony zbiór danych (30 056 segmentów):** [`outputs/parlamint_pl_annotated_dataset.csv.gz`](outputs/parlamint_pl_annotated_dataset.csv.gz)

---

## Zakres badania (RQ1, RQ2, RQ3, H1–H3, H5; bez RQ4)

- **Dane:** Korpus [ParlaMint-PL 5.0](http://hdl.handle.net/11356/2004) (CC BY, Sejm + Senat, 2015–2022) — **633 675** segmentów nie-marszałkowskich → **114 594** segmentów (≥15 słów, 6 głównych klubów, 6 grup CAP) → warstwowa próba **30 056 segmentów** z wagami populacyjnymi Horvitza–Thompsona (+ **100% pełny spis 445 segmentów o bezdomności**).
- **7 strategii komunikacyjnych** (klasyfikacja wieloetykietowa): *atak na przeciwnika\**, *odwołanie do emocji*, *odwołanie do autorytetu*, *my kontra oni*, *odwracanie odpowiedzialności*, *unikanie odpowiedzi*, *legitymizacja działań* + **11 kategorii celów ataku** (z mapowaniem nazwisk polityków z `ParlaMint-PL-listPerson.xml`).
- **Metody (100% zewnętrzne modele API przez OpenRouter, bez lokalnego GPU):**
  - **M1:** TF-IDF (word 1–2 + char 3–5) + regresja logistyczna
  - **M2:** Podobieństwo semantyczne na zewnętrznych embeddingach `baai/bge-m3`
  - **M3 / M3+:** Few-shot SetFit-API (k=32/klasę) oraz 5-fold linear probe na `baai/bge-m3`
  - **M4a–d:** 4 budżetowe modele LLM-as-a-judge (`qwen/qwen3.7-flash`, `deepseek/deepseek-v4.1-flash-1017`, `google/gemini-2.5-flash-lite`, `openai/gpt-4o-mini`) ocenione vs rozłączny **3-rodzinowy *silver standard* (N=600: Claude Haiku 5.5 + GPT-4.1-mini + tie-breaker Gemini 3 Flash)**.

---

## Najważniejsze wyniki

| Hipoteza | Werdykt | Kluczowy wynik |
|---|---|---|
| **H1** (Gospodarka > Pol. zagr.) | **Odrzucona (efekt odwrotny)** | Polityka zagraniczna **47,7%** > Gospodarka **43,3%** (**Δ = −4,4 p.p.**, p = 0,00025; wariant + Obronność −2,7 p.p., weryfikacja segmentu CAP −5,8 p.p., logit klastrowany po `utt_id` OR = 0,75, p < 10⁻⁶). Trend odwraca się dopiero w 2022 r. |
| **H2** (Interakcja `partia × temat`) | **Potwierdzona** | LR χ² = **239,2** (p < 10⁻³⁶). PiS (24,0% → 34,1%, −10,1 p.p.) i KP-PSL (−12,9 p.p.) silnie eskalują w PZ; jedynie Lewica częściej atakuje w gospodarce (62,5% vs 58,9%). |
| **H3** (Cel ataku zależy od tematu) | **Potwierdzona** | χ² = **1 794**, Cramér's V = **0,313** (Gosp. vs PZ, p < 10⁻¹³⁴). Cel *UE / Zagranica* skacze z **1,7%** w gospodarce do **16,7%** w PZ (u PiS **34%**, u Konfederacji **24%**) i **15,9%** w migracjach. |
| **H5** (Stabilność H1 wg metody) | **Potwierdzona co do kierunku** | Wszystkie **6 metod** (M1, M2, M3, M3+, M4a Qwen 3.7, M4b DeepSeek V4.1) dają ten sam kierunek `PZ > Gospodarka` (p < 0,004), ale M2 zawyża skalę niemal 3× (−11,4 p.p. vs −4,4 p.p.). Zgodność dwóch LLM-ów na 29 646 seg.: **89,2% (κ = 0,782)**. |

### Podgląd kluczowych wizualizacji

![Mapa cieplna ataków partia x temat](figures/fig2_heatmap_party_topic.png)

![Sieci kto kogo atakuje](figures/fig3_networks_who_attacks_whom.png)

![Stabilność wniosku H1 względem metody](figures/fig6_h5_stability.png)

---

## Pakiet do ręcznej anotacji (Wynik #7)

Repozytorium zawiera gotowy zestaw do zastąpienia pilotażowego *silver standardu* pełną anotacją ręczną:
1. Otwórz [`outputs/annotator.html`](outputs/annotator.html) w przeglądarce i wczytaj [`outputs/gold_sample_for_human_annotation.csv`](outputs/gold_sample_for_human_annotation.csv) (600 segmentów, w tym 120 wspólnych do obliczenia ludzkiej zgody Cohen's κ).
2. Korzystaj z wytycznych w [`outputs/wytyczne_anotacji.md`](outputs/wytyczne_anotacji.md).
3. Zapisz wynik jako `outputs/gold_human_annotated.csv` i uruchom:
   ```bash
   python src/recompute_with_human_gold.py
   ```

---

## Reprodukcja pełnego pipeline'u

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Pobierz ParlaMint-PL 5.0 (CC BY, CLARIN.SI)
mkdir -p data
curl -L -o data/ParlaMint-PL.tgz "https://www.clarin.si/repository/xmlui/bitstream/handle/11356/2004/ParlaMint-PL.tgz?sequence=23&isAllowed=y"
tar -xzf data/ParlaMint-PL.tgz -C data

# 2. Uruchom pipeline (wymaga zmiennej środowiskowej OPENROUTER_API_KEY)
export OPENROUTER_API_KEY="sk-or-v1-..."
python src/01_parse_parlamint.py
python src/02_build_samples_and_codebook.py
python src/03_build_silver_and_rq1_llms.py
python src/04a_fetch_embeddings.py
python src/04b_eval_rq1_methods.py
python src/05_run_m4_corpus.py --model deepseek/deepseek-v4.1-flash-1017 --slug m4_deepseek_v4_1_flash
python src/05b_run_m4_second_llm.py
python src/06_analyze_all_rqs.py
python src/07_make_figures.py
python src/07b_extract_qualitative_examples.py
python src/08_build_presentation.py
python src/09_write_summary_report.py
```

Łączny koszt API OpenRouter (embeddingi 30k + 3-labowy silver standard + benchmark 4 LLM-ów + 2 pełne przebiegi 30 056 segmentów): **$2,31**.
