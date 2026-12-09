# Wytyczne anotacji strategii komunikacyjnych w debatach parlamentarnych (ParlaMint-PL 5.0)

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
