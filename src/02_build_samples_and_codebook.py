#!/usr/bin/env python3
"""
Step 2: Create:
  1) data/corpus_working.parquet  (~30,000 stratified segments across 6 parties x 6 topic groups + 100% strict homelessness)
  2) data/gold_sample.parquet & outputs/gold_sample_for_human_annotation.csv (N=600 stratified sample)
  3) outputs/wytyczne_anotacji.md (reusable Polish annotation codebook)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

MAJOR_PARTIES = ["PiS", "KO", "KP-PSL", "Lewica", "Konfederacja", "Kukiz15"]
TARGET_TOPICS = [
    "gospodarka",
    "polityka_zagraniczna",
    "obronnosc",
    "mieszkalnictwo",
    "migracje",
    "zdrowie",
]
N_PER_CELL = 1250
SEED = 42


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_parquet(DATA_DIR / "segments_all.parquet")

    # Filter to substantive segments (>=15 words, <=400 words to avoid anomalous giant transcripts)
    # Wait: keep >=15 words; truncate text at 1500 chars only when sending to LLM, keep full text in parquet
    eligible = df[
        (df["party_major"].isin(MAJOR_PARTIES))
        & (df["topic_group"].isin(TARGET_TOPICS))
        & (df["n_words"] >= 15)
    ].copy()

    print(f"Total eligible major-party target-topic segments (>=15 words): {len(eligible):,}")

    sampled_parts = []
    cell_stats = []
    for party in MAJOR_PARTIES:
        for topic in TARGET_TOPICS:
            cell = eligible[(eligible["party_major"] == party) & (eligible["topic_group"] == topic)]
            N_cell = len(cell)
            if N_cell == 0:
                continue
            if N_cell <= N_PER_CELL:
                take = cell.copy()
                w = 1.0
            else:
                # Stratified by year within cell
                take = (
                    cell.groupby("year", group_keys=False)
                    .apply(
                        lambda g: g.sample(
                            n=max(1, int(round(N_PER_CELL * len(g) / N_cell))),
                            random_state=SEED,
                        )
                    )
                )
                # Adjust exact size to N_PER_CELL
                if len(take) > N_PER_CELL:
                    take = take.sample(n=N_PER_CELL, random_state=SEED)
                elif len(take) < N_PER_CELL:
                    rem = cell.drop(index=take.index)
                    extra = rem.sample(n=min(len(rem), N_PER_CELL - len(take)), random_state=SEED)
                    take = pd.concat([take, extra])
                w = N_cell / len(take)

            take = take.copy()
            take["pop_N_cell"] = N_cell
            take["sample_n_cell"] = len(take)
            take["pop_weight"] = w
            take["sample_source"] = "stratified_main"
            sampled_parts.append(take)
            cell_stats.append(
                {"party": party, "topic": topic, "pop_N": N_cell, "sample_n": len(take), "weight": round(w, 4)}
            )

    working = pd.concat(sampled_parts, ignore_index=True)

    # Add 100% of ALL strict homelessness segments (>=15 words, any party/topic) not already in working
    homeless_all = df[(df["is_homeless_strict"]) & (df["n_words"] >= 15)].copy()
    existing_ids = set(working["seg_id"])
    homeless_extra = homeless_all[~homeless_all["seg_id"].isin(existing_ids)].copy()
    homeless_extra["pop_N_cell"] = len(homeless_all)
    homeless_extra["sample_n_cell"] = len(homeless_all)
    homeless_extra["pop_weight"] = 1.0
    homeless_extra["sample_source"] = "homeless_census_extra"

    working = pd.concat([working, homeless_extra], ignore_index=True)
    # Mark all strict homelessness segments
    working["in_homeless_case_study"] = working["is_homeless_strict"]
    working.to_parquet(DATA_DIR / "corpus_working.parquet", index=False)

    print(f"Saved data/corpus_working.parquet: {len(working):,} segments")
    print(f"  - Main stratified (6 parties x 6 topics): {(working['sample_source']=='stratified_main').sum():,}")
    print(f"  - Extra homelessness census segments:     {(working['sample_source']=='homeless_census_extra').sum():,}")
    print(f"  - Total strict homelessness in working:   {working['in_homeless_case_study'].sum():,}")

    # Build N=600 stratified gold sample (balanced across 6 parties x 6 topics + homelessness)
    # Target: ~15 per cell across 36 cells = 540, plus 60 from homelessness/additional balance = 600
    gold_parts = []
    main_only = working[working["sample_source"] == "stratified_main"]
    for party in MAJOR_PARTIES:
        for topic in TARGET_TOPICS:
            cell = main_only[(main_only["party_major"] == party) & (main_only["topic_group"] == topic)]
            k = min(15, len(cell))
            gold_parts.append(cell.sample(n=k, random_state=SEED + 100))

    gold_df = pd.concat(gold_parts, ignore_index=True)
    gold_ids = set(gold_df["seg_id"])
    # Add 40 homelessness segments + 20 extra from largest topics to reach exact N=600
    hom_rem = working[(working["in_homeless_case_study"]) & (~working["seg_id"].isin(gold_ids))]
    hom_take = hom_rem.sample(n=min(40, len(hom_rem)), random_state=SEED + 200)
    gold_df = pd.concat([gold_df, hom_take], ignore_index=True)
    gold_ids = set(gold_df["seg_id"])

    need = 600 - len(gold_df)
    if need > 0:
        pool = main_only[
            (~main_only["seg_id"].isin(gold_ids))
            & (main_only["topic_group"].isin(["gospodarka", "polityka_zagraniczna", "zdrowie", "mieszkalnictwo", "migracje"]))
        ]
        gold_df = pd.concat([gold_df, pool.sample(n=need, random_state=SEED + 300)], ignore_index=True)

    # Shuffle and assign annotation slots (for dual human annotation: 120 overlap, 240 each unique -> 360 each)
    gold_df = gold_df.sample(frac=1.0, random_state=SEED + 400).reset_index(drop=True)
    gold_df["gold_idx"] = np.arange(1, len(gold_df) + 1)
    gold_df["human_annotator_slot"] = [
        "OBOJE_OVERLAP" if i < 120 else ("ANOTATOR_1_KAMIL" if i < 360 else "ANOTATOR_2_ALEKSANDER")
        for i in range(len(gold_df))
    ]
    gold_df.to_parquet(DATA_DIR / "gold_sample.parquet", index=False)

    # Export clean CSV template for human annotation
    export_cols = [
        "gold_idx",
        "human_annotator_slot",
        "seg_id",
        "date",
        "body",
        "party_major",
        "status_resolved",
        "speaker_name",
        "topic_group",
        "topic_en",
        "in_homeless_case_study",
        "text",
    ]
    human_csv = gold_df[export_cols].copy()
    for col in [
        "atak_na_przeciwnika",
        "odwolanie_do_emocji",
        "odwolanie_do_autorytetu",
        "my_kontra_oni",
        "odwracanie_odpowiedzialnosci",
        "unikanie_odpowiedzi",
        "legitymizacja_dzialan",
        "cel_ataku_typ",
        "cel_ataku_podmiot",
        "uwagi",
    ]:
        human_csv[col] = ""
    human_csv.to_csv(OUT_DIR / "gold_sample_for_human_annotation.csv", index=False, encoding="utf-8-sig")

    # Save sampling stats
    with open(DATA_DIR / "sampling_summary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_working_total": int(len(working)),
                "n_main_stratified": int((working["sample_source"] == "stratified_main").sum()),
                "n_homeless_total_in_working": int(working["in_homeless_case_study"].sum()),
                "n_gold": int(len(gold_df)),
                "gold_by_party": gold_df["party_major"].value_counts().to_dict(),
                "gold_by_topic": gold_df["topic_group"].value_counts().to_dict(),
                "cell_stats": cell_stats,
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    # Write Polish Annotation Guidelines (Deliverable #7)
    codebook = """# Wytyczne anotacji strategii komunikacyjnych w debatach parlamentarnych (ParlaMint-PL 5.0)

**Autorzy projektu:** Kamil Krzemiński, Aleksander Majkowski  
**Jednostka analizy:** pojedynczy segment (`<seg>`, akapit wypowiedzi w ParlaMint-PL 5.0, z wyłączeniem marszałka prowadzącego obrady).  
**Format etykietowania:** klasyfikacja wieloetykietowa (*multi-label*) — jeden segment może zawierać 0, 1 lub kilka strategii jednocześnie. Każda strategia kodowana binarnie (`0` = brak, `1` = obecna).

---

## 1. Definicje operacyjne strategii (7 kategorii)

| Klucz | Strategia | Definicja operacyjna | Przykłady pozytywne (`1`) | Przykłady negatywne (`0`) |
|---|---|---|---|---|
| `atak_na_przeciwnika` | **Atak na przeciwnika*** *(główna)* | Przypisywanie winy, podważanie kompetencji, wiarygodności lub intencji, oskarżenia o błędy, kłamstwo, nieudolność lub szkodliwe działania wobec innej partii, polityka, rządu, poprzednich rządów lub instytucji UE. | *„Przez osiem lat waszych rządów zadłużyliście Polskę i nie zrobiliście nic dla rodzin.”*, *„Pan minister kłamie z tej mównicy.”*, *„Rząd PiS celowo niszczy małych przedsiębiorców.”* | Merytoryczna uwaga do przepisu bez personalnego/partyjnego oskarżenia (*„Art. 5 wymaga doprecyzowania terminu wejścia w życie.”*), formalne zgłoszenie poprawki. |
| `odwolanie_do_emocji` | **Odwołanie do emocji** | Wywoływanie strachu, grozy, gniewu, wstydu, współczucia, dumy lub nadziei jako główny środek perswazji zamiast chłodnego argumentu merytorycznego. | *„Polacy boją się jutrzejszego dnia, starsi ludzie płaczą w aptekach, a wy macie serca z kamienia!”* | Neutralne przytoczenie statystyki bez języka emocjonalnego (*„Inflacja wyniosła 5,1% r/r.”*). |
| `odwolanie_do_autorytetu` | **Odwołanie do autorytetu** | Powoływanie się na ekspertów, naukowców, instytucje (NIK, GUS, NBP, TK, Komisja Wenecka, OECD, WHO), raporty, twarde dane statystyczne, prawo/Konstytucję lub autorytety historyczne jako źródło racji. | *„Z raportu NIK oraz danych GUS jednoznacznie wynika, że...”*, *„Jak wskazywał prof. Balcerowicz / Jan Paweł II...”* | Ogólnikowe *„wszyscy wiedzą”*, *„ludzie mówią”*. |
| `my_kontra_oni` | **My kontra oni** | Wyraźne budowanie polaryzującego podziału na „nas” (uczciwych, zwykłych obywateli, patriotów, prawdziwych obrońców Polski) i „ich” (elity, układ, zdrajców, obóz przeciwny). | *„My stoimy po stronie polskich rodzin, a oni zawsze wybierają interesy Brukseli i korporacji.”* | Zwykłe użycie *„my jako Sejm”* w sensie inkluzywnym. |
| `odwracanie_odpowiedzialnosci` | **Odwracanie odpowiedzialności** | Przerzucanie winy za bieżące problemy na poprzedników, opozycję, czynniki zewnętrzne (UE, pandemia, wojna, samorządy, sądy), aby zdjąć odpowiedzialność z własnego obozu. | *„Drożyzna to nie nasza wina, tylko Putinflacja i decyzje Komisji Europejskiej oraz zaniedbania PO z lat 2007–2015.”* | Samodzielna krytyka bez kontekstu obrony własnych działań przed zarzutem. |
| `unikanie_odpowiedzi` | **Unikanie odpowiedzi** | Jawna zmiana tematu, odpowiadanie na inne pytanie niż zadane, ucieczka w ogólne frazesy lub kontratak zamiast odniesienia się do konkretnego zarzutu/pytania. | *„Pyta pan o koszty projektu X, a ja zapytam, dlaczego nie zagłosowaliście za ustawą Y trzy lata temu?”* | Krótka, rzeczowa odpowiedź na zadane pytanie lub zapowiedź odpowiedzi pisemnej z podaniem terminu. |
| `legitymizacja_dzialan` | **Legitymizacja działań** | Przedstawianie własnych ustaw, decyzji lub programu jako koniecznych, racjonalnych, odpowiedzialnych, słusznych i zgodnych z wolą wyborców / interesem państwa. | *„Ta ustawa jest niezbędna, odpowiedzialna i dokładnie tego oczekują od nas polscy obywatele, którzy dali nam mandat.”* | Neutralny opis mechanizmu ustawy bez wartościowania legitymizującego. |

---

## 2. Klasyfikacja celu ataku (`cel_ataku_typ` i `cel_ataku_podmiot`)

Wypełniane **wyłącznie wtedy, gdy `atak_na_przeciwnika = 1`** (w przeciwnym razie `brak`).

### Kategorie główne (`cel_ataku_typ`):
1. `rzad_obecny` — obecny rząd jako całość (Rada Ministrów 2015–2022, premier, ministerstwa bez wskazania innej partii niż obóz rządzący).
2. `partia_pis` — Prawo i Sprawiedliwość / Zjednoczona Prawica jako partia/klub.
3. `partia_ko` — Platforma Obywatelska / Koalicja Obywatelska / Nowoczesna.
4. `partia_lewica` — Lewica / SLD / Wiosna / Razem.
5. `partia_psl` — PSL / Koalicja Polska.
6. `partia_konfederacja` — Konfederacja (RN / KORWiN / Wolność).
7. `partia_kukiz15` — Kukiz'15.
8. `poprzednie_rzady` — ogólne odniesienie do poprzednich rządów (np. *„przez 8 lat”*, *„poprzednicy”*, *„rząd PO-PSL”* bez wskazania pojedynczej partii).
9. `ue_zagranica` — instytucje UE (Komisja Europejska, TSUE, Parlament Europejski), Niemcy, Rosja lub inne państwa/instytucje zagraniczne.
10. `opozycja_ogolnie` — atak na opozycję jako całość (*„totalna opozycja”*, *„państwo z opozycji”*).
11. `inne` — sądy/kasta, media, samorządy, korporacje, grupy interesu itp.

Dodatkowo w polu `cel_ataku_podmiot` wpisujemy **dokładną nazwę / nazwisko zaatakowanego polityka lub instytucji** (jeśli pojawia się w tekście, np. `Mateusz Morawiecki`, `Donald Tusk`, `Komisja Europejska`) — nazwiska polityków mapujemy automatycznie na partię na podstawie `ParlaMint-PL-listPerson.xml`.

---

## 3. Reguły rozstrzygania przypadków granicznych

1. **Krytyka merytoryczna vs. atak:** Samo stwierdzenie *„Ustawa ma wadę legislacyjną w art. 3 i spowoduje wzrost kosztów”* to krytyka merytoryczna (`atak = 0`). Atak (`atak = 1`) pojawia się, gdy mówca **przypisuje winę, złe intencje, kłamstwo, niekompetencję lub szkodliwość konkretnemu aktorowi politycznemu**.
2. **Pytania retoryczne z oskarżeniem:** *„Dlaczego rząd okłamuje polskich pacjentów?”* → `atak_na_przeciwnika = 1`, cel = `rzad_obecny`.
3. **Ironia i sarkazm:** Wyraźnie ironiczne drwiny z przeciwnika politycznego kodujemy jako `atak_na_przeciwnika = 1`.
4. **Brak znajomości pełnego kontekstu (pojedynczy akapit):** Oceniamy **wyłącznie to, co wynika z tekstu segmentu** (oraz jawnej informacji, z jakiej partii jest mówca — do rozróżnienia „my” vs „oni”). Nie dopowiadamy ukrytego kontekstu spoza tekstu.
5. **Protokół dwuosobowej anotacji (`gold_sample_for_human_annotation.csv`):**
   - Wiersze `1–120` (`OBOJE_OVERLAP`): niezależnie oznaczają obaj anotatorzy → służy do obliczenia ludzkiej zgodności **Cohen's κ** oraz uzgodnienia spornych przykładów.
   - Wiersze `121–360`: Anotator 1 (Kamil).
   - Wiersze `361–600`: Anotator 2 (Aleksander).
"""
    (OUT_DIR / "wytyczne_anotacji.md").write_text(codebook, encoding="utf-8")
    print("Saved outputs/gold_sample_for_human_annotation.csv and outputs/wytyczne_anotacji.md")


if __name__ == "__main__":
    main()
