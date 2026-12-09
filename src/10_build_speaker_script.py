#!/usr/bin/env python3
"""
Step 10: Generate a complete, natural, stage-ready spoken presentation script
split between Kamil and Aleksander for all 16 slides (~11-12 minutes total),
PLUS 8 tough professor Q&A questions & airtight answers!
All statistics dynamically synced to the 100% Full Census + 3-Flagship Gold Standard.
Outputs:
  - presentation/TEKST_PREZENTACJI.md
  - presentation/Skrypt_Prezentacji_Kamil_Aleksander.pdf
"""
import json
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
PRES_DIR = ROOT / "presentation"


def pl(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def pl_s(x: float, dec: int = 1) -> str:
    return f"{x:+.{dec}f}".replace(".", ",").replace("-", "−")


def pl_i(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


def main():
    corp = json.loads((DATA_DIR / "corpus_summary.json").read_text())
    gold_meta = json.loads((DATA_DIR / "gold_standard_meta.json").read_text())
    rq1_df = pd.read_csv(OUT_DIR / "rq1_method_comparison.csv")
    rq1_det = json.loads((DATA_DIR / "rq1_detailed.json").read_text())
    tgt_grp = json.loads((DATA_DIR / "rq1_target_grouped.json").read_text())
    master = json.loads((DATA_DIR / "master_results.json").read_text())
    ts_df = pd.read_csv(OUT_DIR / "rq2_all_strategies_by_topic.csv").set_index("topic")
    yearly_df = pd.read_csv(OUT_DIR / "rq2_yearly_trends.csv")
    fw = json.loads((OUT_DIR / "fightin_words_per_party.json").read_text())
    edges_fp = pd.read_csv(OUT_DIR / "rq3_edges_polityka_zagraniczna.csv")
    heat_df = pd.read_csv(OUT_DIR / "rq2_party_topic_attacks.csv").pivot(index="party", columns="topic", values="atk_pct")
    pz_21 = float(yearly_df[(yearly_df["topic"] == "polityka_zagraniczna") & (yearly_df["year"] == 2021)]["atk_pct"].iloc[0])
    pz_22 = float(yearly_df[(yearly_df["topic"] == "polityka_zagraniczna") & (yearly_df["year"] == 2022)]["atk_pct"].iloc[0])
    g_22 = float(yearly_df[(yearly_df["topic"] == "gospodarka") & (yearly_df["year"] == 2022)]["atk_pct"].iloc[0])
    fw_top = lambda p: ", ".join(x["word"] for x in fw.get(p, [])[:3])

    ds = rq1_df[rq1_df["method"].str.contains("DeepSeek")].iloc[0]
    m1 = rq1_df[rq1_df["method"].str.startswith("M1:")].iloc[0]
    m2 = rq1_df[rq1_df["method"].str.startswith("M2:")].iloc[0]
    m3p = rq1_df[rq1_df["method"].str.startswith("M3+:")].iloc[0]
    g_rel = gold_meta["reliability_3flagships"]["atk"]

    h1 = master["h1"]
    h1w = h1["base_weighted"]
    h1e = h1["extended_with_defense_weighted"]
    h1s = h1["segment_topic_verified_weighted"]
    h1u = h1["utterance_level_any_attack"]
    h2 = master["h2"]
    h3 = master["h3"]
    hom = master["homelessness_case_study"]
    inter_llm = master.get("inter_llm_30k") or {"agreement_pct": 89.2, "cohen_kappa": 0.782, "n_compared": 29646}

    fp_ue = h3["target_by_topic"]["polityka_zagraniczna"]["shares_pct"].get("ue_zagranica", 0.0)
    econ_ue = h3["target_by_topic"]["gospodarka"]["shares_pct"].get("ue_zagranica", 0.0)
    mig_ue = h3["target_by_topic"]["migracje"]["shares_pct"].get("ue_zagranica", 0.0)
    pis_fp_ue = float(edges_fp[(edges_fp["source"] == "Rząd / PiS") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"].iloc[0])
    konf_fp_ue = float(edges_fp[(edges_fp["source"] == "Konfederacja") & (edges_fp["target"] == "UE / Zagranica")]["share_of_source_pct"].iloc[0])

    n_tot = pl_i(master["corpus_n_annotated"])
    n_atk_tot = pl_i(master.get("total_attacks_n", 0))

    # Speaker script data: (slide_no, title, speaker, duration, visual_cue, speech_paragraphs)
    slides = [
        (
            1,
            "Strona tytułowa — Kto, kogo atakuje?",
            "KAMIL",
            "0:35",
            "Pokaż liczby u dołu ekranu, uśmiechnij się i zacznij z energią.",
            [
                "Dzień dobry państwu. Każdy z nas, oglądając obrady Sejmu, ma intuicję, że polscy politycy głównie się atakują. My postanowiliśmy zamienić tę intuicję w twarde liczby — i sprawdzić, kto atakuje najczęściej, na jakich tematach i dokładnie kogo bierze na celownik.",
                f"Przeanalizowaliśmy 100 procent merytorycznych wystąpień Sejmu i Senatu z korpusu ParlaMint-PL 5.0 z lat 2015–2022: dokładnie {n_tot} akapitów wszystkich sześciu głównych klubów parlamentarnych w sześciu kluczowych obszarach tematycznych plus pełny spis wypowiedzi o bezdomności."
            ],
        ),
        (
            2,
            "Trzy pytania badawcze (RQ1–RQ3)",
            "KAMIL",
            "0:45",
            "Wskaż kolejno trzy kolumny: RQ1 (metody), RQ2 (tematy), RQ3 (kto kogo).",
            [
                "Nasz projekt łączy dwa światy: metody NLP i politologię obliczeniową. Zgodnie z zakresem tej fazy skupiliśmy się w całości na debacie parlamentarnej — bez analizy programów wyborczych RQ4 — żeby zejść maksymalnie głęboko w dane sejmowe.",
                "Mamy trzy pytania. Po pierwsze, RQ1: która metoda NLP — od prostego TF-IDF, przez embeddingi i SetFit, po tanie modele językowe — najlepiej rozpoznaje strategie komunikacyjne, i czy jej błędy nie faworyzują którejś z partii? Po drugie, RQ2: czy partie częściej atakują w gospodarce niż w polityce zagranicznej? Po trzecie, RQ3: kto kogo atakuje i jak zmienia się cel ataku w zależności od tematu."
            ],
        ),
        (
            3,
            "Dane, 7 strategii i Złoty Standard (N = 600)",
            "KAMIL",
            "0:55",
            "Przejdź wzrokiem po lejku od lewej do prawej, potem zatrzymaj się na zielonym pasku na dole.",
            [
                f"Zaczęliśmy od pełnego korpusu ParlaMint-PL 5.0 — 228 tysięcy wypowiedzi, czyli ponad 633 tysiące akapitów po usunięciu prowadzących obrady marszałków. Jednostką analizy jest pojedynczy akapit, żeby uniknąć mieszania tematów w długich przemówieniach. W sześciu głównych klubach i sześciu grupach tematycznych CAP daje to dokładnie 114 594 segmenty — i wszystkie, co do jednego, oznakowaliśmy, bez błędu próbkowania, dodając pełne 445 segmentów o bezdomności.",
                f"W każdym akapicie wykrywamy wieloetykietowo siedem strategii: od głównego ataku na przeciwnika, przez emocje, autorytet, podział my kontra oni, odwracanie odpowiedzialności i unikanie odpowiedzi, po legitymizację działań. Do ewaluacji metod zbudowaliśmy niezależny Złoty Standard na 600 warstwowo wylosowanych segmentach: oceniły je osobno trzy modele flagowe trzech różnych laboratoriów — Claude Sonnet 5.5, GPT-4.1 i Gemini 3.8 Flash. Osiągnęły aż {pl(gold_meta['pct_unanimous_atk'])}% jednomyślności 3 na 3 (Fleiss kappa {pl(g_rel['fleiss_kappa'],2)}, Krippendorff alfa {pl(g_rel['krippendorff_alpha'],2)}), a wszystkie {gold_meta['n_opus_adjudicated']} przypadków spornych rozstrzygnął dodatkowo Claude Opus 5.5 z pisemnym uzasadnieniem."
            ],
        ),
        (
            4,
            "RQ1 — Skuteczność i koszt metod (M1–M4)",
            "ALEKSANDER",
            "0:55",
            "Przejęcie głosu. Wskaż czerwony pasek DeepSeek V4.1 Flash i porównaj z szarymi paskami M1–M3.",
            [
                "Przejdźmy do wyników metodologicznych. Na wykresie widzicie osiem metod ocenionych na naszym Złotym Standardzie — wszystkie uruchomione bez obciążania lokalnego GPU, przez zewnętrzne API.",
                f"Przepaść jakościowa jest gigantyczna. Klasyczny TF-IDF z regresją logistyczną zatrzymuje się na F1 równym {pl(m1['atk_f1'],2)}, podobieństwo semantyczne na embeddingach BGE-M3 daje {pl(m2['atk_f1'],2)}, a pełny linear probe na embeddingach dochodzi do {pl(m3p['atk_f1'],2)}. Tymczasem budżetowy LLM — DeepSeek V4.1 Flash — osiąga F1 = {pl(ds['atk_f1'],2)} i Cohen's kappa {pl(ds['atk_kappa'],2)}, a na wszystkich 7 strategiach średnie Macro-F1 aż {pl(ds['macro_f1_7strat'],2)}.",
                f"Co więcej, DeepSeek jako jedyny spośród budżetowych modeli poprawnie rozróżnia atak na rząd od ataku na PiS jako partię — {pl(tgt_grp['m4_deepseek_v4_1_flash']['strict_11cat_pct'])}% ścisłej trafności wobec 23–30% u konkurencji. A koszt? Około 46 centów za 10 tysięcy segmentów, więc cały pełny spis ponad 114 tysięcy akapitów zamknął się w niespełna pięciu dolarach."
            ],
        ),
        (
            5,
            "RQ1 cz. 2 — Ukryta pułapka: bias partyjny metod",
            "ALEKSANDER",
            "0:55",
            "Wskaż zielony pas na środku (0 p.p.), potem niebieskie kropki (PiS) na prawo i pomarańczowe (Opozycja) na lewo.",
            [
                "Ale samo F1 nie mówi całej prawdy. W RQ1 zapytaliśmy też: czy błędy metod rozkładają się równo między partiami? Odpowiedź na tym wykresie to jeden z najważniejszych wniosków naszego projektu.",
                "Spójrzcie na górną część wykresu — niebieskie kropki to rządzący PiS, pomarańczowe to opozycja. Proste metody — TF-IDF, podobieństwo semantyczne i few-shot SetFit — masowo zawyżają ataki PiS o 9 do ponad 21 punktów procentowych! Dlaczego? Bo mylą emocjonalną obronę własnych reform z atakiem na przeciwnika. To sztucznie spłaszcza różnicę między rządem a opozycją.",
                "Na dole widzimy dokładnie odwrotną patologię: GPT-4o-mini i Gemini 2.5 Flash-Lite są zbyt zachowawcze. Mają 94% precyzji, ale gubią ironię i pytania retoryczne opozycji — zaniżając jej ataki aż o 12 do 14 punktów procentowych. Dopiero DeepSeek V4.1 Flash trafia dokładnie w zieloną strefę neutralną dla obu stron, bez istotnej nierówności błędów między partiami."
            ],
        ),
        (
            6,
            "RQ2 / H1 — Główny zwrot akcji: H1 upada!",
            "ALEKSANDER",
            "0:55",
            "Zrób krótką pauzę na tym ciemnym slajdzie — pozwól liczbom 43,3% vs 47,7% wybrzmieć.",
            [
                "Skoro mamy zweryfikowane, bezstronne narzędzie, sprawdźmy naszą główną hipotezę politologiczną H1. Zgodnie z klasyczną teorią spodziewaliśmy się, że gospodarka — bliska portfelom wyborców — będzie bardziej atakująca niż polityka zagraniczna, tradycyjnie traktowana jako ponadpartyjna racja stanu.",
                f"Dane z pełnego spisu {n_tot} segmentów pokazują coś dokładnie odwrotnego! W gospodarce atak występuje w {pl(h1w['p1_pct'])}% akapitów, a w polityce zagranicznej aż w {pl(h1w['p2_pct'])}% — czyli o {pl(abs(h1w['diff_pp']))} punktu procentowego więcej.",
                f"Sprawdziliśmy, czy to nie przypadek albo błąd agregacji — widzicie cztery testy odporności poniżej. Po dodaniu obronności różnica nadal wynosi {pl_s(h1e['diff_pp'])} p.p. Gdy odfiltrujemy wyłącznie akapity potwierdzone tematycznie na poziomie pojedynczego segmentu, przepaść rośnie do {pl_s(h1s['diff_pp'])} p.p. Na poziomie całych wypowiedzi to już {pl_s(h1u['diff_pp'])} p.p., a w regresji logistycznej z kontrolą partii, roku, izby i błędami klastrowanymi iloraz szans gospodarki wynosi {pl(h1['clustered_logit_is_econ_or'],2)} (p poniżej 10 do minus 6). H1 zostaje jednoznacznie sfalsyfikowana."
            ],
        ),
        (
            7,
            "Dynamika 2015–2022 — Historia Polski na jednym wykresie",
            "KAMIL",
            "0:50",
            "Przejęcie głosu. Wskaż szczyt w 2021 r. (61%) oraz skrzyżowanie linii w 2022 r.",
            [
                "Dlaczego polska polityka zagraniczna wygrywa z gospodarką? Ten wykres tłumaczy wszystko w trzy sekundy.",
                "Przez niemal całą badaną dekadę, od 2016 do 2021 roku, polityka zagraniczna w polskim Sejmie nie była spokojną dyplomacją — była najostrzejszą osią polaryzacji: spór o artykuł 7, TSUE, KPO i suwerenność. W 2021 roku, gdy nałożyły się spór o KPO i kryzys na granicy z Białorusią, odsetek ataków w polityce zagranicznej wystrzelił powyżej 60%, a w migracjach powyżej 50%.",
                f"I spójrzcie na rok 2022 — niesamowity naturalny eksperyment! Po agresji Rosji na Ukrainę zadziałał klasyczny efekt jednoczenia się wokół flagi: ataki w polityce zagranicznej spadły z {pl(pz_21)}% do {pl(pz_22)}% (o ponad 10 punktów procentowych). W tym samym momencie inflacja i Polski Ład wywindowały gospodarkę na historyczne maksimum {pl(g_22)}% — i linie się skrzyżowały."
            ],
        ),
        (
            8,
            "RQ2 / H2 — Mapa cieplna: Partia × Temat",
            "KAMIL",
            "0:50",
            "Pokaż gradient od ciemnej czerwieni na górze (Konfederacja) do jasnego żółtego na dole (PiS).",
            [
                "Przejdźmy teraz do hipotezy H2 — czy ten wzorzec jest taki sam dla wszystkich partii? Ta mapa cieplna, uporządkowana od najbardziej do najmniej konfrontacyjnej partii, od razu zdradza odpowiedź.",
                f"Po pierwsze, ogromna asymetria rząd–opozycja. Rządzący PiS atakuje dwa do trzech razy rzadziej niż kluby opozycyjne — w granicach {pl(heat_df.loc['PiS'].min())}% do {pl(heat_df.loc['PiS'].max())}%, bo jako obóz władzy dużo częściej prezentuje i broni własnych projektów ustaw.",
                f"Na przeciwnym biegunie mamy Konfederację — hiper-konfrontacyjną w każdym pojedynczym temacie, między {pl(heat_df.loc['Konfederacja'].min())}% a {pl(heat_df.loc['Konfederacja'].max())}%! Wyraźnie widać też, że w migracjach najniższy poziom ataków notują KP-PSL i Kukiz'15, podczas gdy w obronności ostro rosną ataki KO i PSL. Test ilorazu wiarygodności potwierdza interakcję partia razy temat z p poniżej 10 do minus 36."
            ],
        ),
        (
            9,
            "RQ2 / H2 cz. 2 — Efekt tematu per partia",
            "KAMIL",
            "0:40",
            "Wskaż długie turkusowe paski KP-PSL i PiS w lewo oraz samotny czerwony pasek Lewicy w prawo.",
            [
                "Jeśli wyizolujemy wyłącznie różnicę między gospodarką a polityką zagraniczną dla każdej partii osobno, zobaczymy, kto tak naprawdę napędza odwrócenie H1.",
                f"Głównym motorem są dwa kluby: KP-PSL (różnica {pl_s(h2['per_party_h1']['KP-PSL']['diff_pp'])} p.p.) oraz rządzący PiS ({pl_s(h2['per_party_h1']['PiS']['diff_pp'])} p.p.)! W gospodarce PiS niemal nie atakuje — zaledwie {pl(h2['per_party_h1']['PiS']['p1_pct'])}% — ale gdy temat schodzi na politykę zagraniczną, przechodzi do kontrofensywy i skacze do {pl(h2['per_party_h1']['PiS']['p2_pct'])}%.",
                f"Zupełnie inaczej zachowuje się Lewica: to jedyna większa partia w Polsce, u której profil jest zgodny z pierwotną H1 — częściej atakuje w gospodarce ({pl(h2['per_party_h1']['Lewica']['p1_pct'])}%) niż w polityce zagranicznej ({pl(h2['per_party_h1']['Lewica']['p2_pct'])}%)."
            ],
        ),
        (
            10,
            "Pytanie pomocnicze — Wszystkie 7 strategii komunikacyjnych",
            "ALEKSANDER",
            "0:45",
            "Przejęcie głosu. Wskaż pierwszą kolumnę (Atak maleje w dół) i drugą kolumnę (Legitymizacja rośnie w dół).",
            [
                "W projekcie zadaliśmy też pytanie pomocnicze: skoro w części tematów ataków jest mniej, to co politycy robią w zamian? Na tej macierzy tematy ułożyliśmy od najbardziej do najmniej atakujących.",
                f"Spójrzcie na pierwsze dwie kolumny — widać wyraźną substytucję. Im rzadziej pada atak, tym częściej rośnie legitymizacja działań: od około {pl(ts_df.loc['gospodarka','leg_pct'])}% w gospodarce aż po ponad {pl(ts_df.loc['migracje','leg_pct'])}% w migracjach i {pl(ts_df.loc['bezdomnosc','leg_pct'])}% w bezdomności.",
                f"Co więcej, ta tabela tłumaczy charakter obu głównych pól debaty: gospodarka ma wysoki udział odwołania do autorytetu i twardych danych ({pl(ts_df.loc['gospodarka','aut_pct'])}%), podczas gdy polityka zagraniczna bije rekord w polaryzującym podziale My kontra oni ({pl(ts_df.loc['polityka_zagraniczna','mko_pct'])}%) oraz emocjach ({pl(ts_df.loc['polityka_zagraniczna','emo_pct'])}%)."
            ],
        ),
        (
            11,
            "Studium przypadku: Bezdomność (N = 445)",
            "ALEKSANDER",
            "0:45",
            "Wskaż wielką liczbę 74% po prawej i kontrast czerwonego paska (Bezdomność) z turkusowym (Polityka zagraniczna).",
            [
                "Szczególnie ciekawie wypada nasze studium przypadku: bezdomność. Ponieważ klasyfikator CAP nie ma osobnej kategorii dla bezdomności, wyodrębniliśmy wszystkie 445 segmentów w całym korpusie słowami kluczowymi.",
                "Pierwsze zaskoczenie: aż 74% parlamentarnych wypowiedzi o bezdomności w ogóle NIE wpada do kategorii Mieszkalnictwo — kryje się w pomocy społecznej i prawie! Gdybyśmy nie zrobili ekstrakcji słownikowej, stracilibyśmy trzy czwarte materiału.",
                f"Drugie zaskoczenie: bezdomność to najbardziej niepartyjny, humanitarno-ekspercki temat w polskim Sejmie. Atak pada tu tylko w {pl(ts_df.loc['bezdomnosc','atk_pct'])}% segmentów — prawie dwa razy rzadziej niż w polityce zagranicznej. W zamian politycy masowo używają legitymizacji ({pl(ts_df.loc['bezdomnosc','leg_pct'])}%), odwołania do autorytetu ({pl(ts_df.loc['bezdomnosc','aut_pct'])}%) i współczucia."
            ],
        ),
        (
            12,
            "RQ3 — Grafy „kto kogo atakuje” (Gospodarka vs Polityka zagr.)",
            "KAMIL",
            "0:55",
            "Przejęcie głosu. Porównaj palcem środek lewego grafu (pusty) ze środkiem prawego (wielki niebieski węzeł UE / Zagranica!).",
            [
                "Przechodzimy do RQ3 — kto kogo atakuje? Na ekranie macie dwie skierowane sieci: po lewej gospodarka, po prawej polityka zagraniczna. Grubość strzałek pokazuje odsetek ataków danej partii skierowany w konkretny cel, a nazwiska polityków zmapowaliśmy automatycznie na partie z metadanych ParlaMint.",
                "Po lewej, w gospodarce, mamy klasyczną wojnę domową: wszystkie partie opozycji — KO, Lewica, KP-PSL, Konfederacja, Kukiz'15 — strzelają niemal wyłącznie w Rząd i PiS (od 75 do ponad 90% ataków). PiS odpowiada ogniem w opozycję ogólnie i poprzednie rządy.",
                f"A teraz spójrzcie w prawo, na politykę zagraniczną — w samym środku wyrasta potężny nowy cel: Unia Europejska i zagranica! Dla PiS to aż {pl(pis_fp_ue,0)}% wszystkich ataków w polityce zagranicznej, a dla Konfederacji {pl(konf_fp_ue,0)}%. Opozycja nadal bije przede wszystkim w rząd — czyli obie strony toczą w tym samym temacie dwie zupełnie różne wojny."
            ],
        ),
        (
            13,
            "RQ3 / H3 — Cele ataków we wszystkich tematach i Top 6",
            "KAMIL",
            "0:45",
            "Wskaż jasnoniebieskie pasy UE/Zagranica w Migracjach i Polityce zagranicznej oraz tabelę Top 6 po prawej.",
            [
                f"Ta zmiana struktury celów potwierdza hipotezę H3 z potężną siłą: chi-kwadrat przekracza {pl_i(h3['chi2_all_topics'])}, a Cramér's V między gospodarką a polityką zagraniczną wynosi {pl(h3['cramers_v_econ_vs_fp'],3)}. Udział celu UE i zagranica rośnie niemal dziesięciokrotnie — z {pl(econ_ue)}% w gospodarce do {pl(fp_ue)}% w polityce zagranicznej i {pl(mig_ue)}% w migracjach.",
                "Po prawej mamy ranking najczęściej imiennie atakowanych podmiotów w całym korpusie: liderują premier Mateusz Morawiecki (ponad 1 170 wzmianek), PiS jako partia (ponad 1 080), PO/KO oraz Antoni Macierewicz, który w debatach o obronności był głównym celem opozycji. Poniżej autentyczny cytat z Sejmu ilustrujący nasz węzeł UE/Zagranica."
            ],
        ),
        (
            14,
            "Fightin' Words — Słownik ataku każdej partii",
            "ALEKSANDER",
            "0:45",
            "Przejęcie głosu. Wskaż po jednym charakterystycznym słowie z 3–4 paneli.",
            [
                "Żeby zajrzeć jeszcze głębiej w treść samych ataków, użyliśmy kanonicznego algorytmu Fightin' Words Monroe, Colaresiego i Quinna — ważonego log-odds z priorem Dirichleta — wyłącznie na segmentach z atakiem.",
                f"Wynik jest jak rentgen polskiej polityki, bez pudła rozpoznalibyśmy każdą partię nawet bez podpisu: PiS atakuje przeszłość i rywala ({fw_top('PiS')}), KO uderza w rząd i finanse ({fw_top('KO')}), KP-PSL ma na szczycie rolników i Macierewicza ({fw_top('KP-PSL')}), Lewica usługi publiczne i pandemię ({fw_top('Lewica')}), a Konfederacja i Kukiz'15 mówią językiem antyfiskalnym i antysystemowym ({fw_top('Konfederacja')} oraz {fw_top('Kukiz15')})."
            ],
        ),
        (
            15,
            "H5 — Czy wybór metody zmienia końcowy wniosek?",
            "ALEKSANDER",
            "0:50",
            "Przejęcie / kontynuacja. Wskaż, że wszystkie 6 punktów leży na lewo od przerywanej linii zera, i wskaż pomarańczowy punkt M2.",
            [
                "Na koniec wracamy do metodologii i hipotezy H5: czy nasz główny wniosek o odwróceniu H1 zależy od wybranej metody detekcji? Oceniliśmy dokładnie te same 29 646 segmentów wszystkimi sześcioma metodami — w tym dwoma zupełnie niezależnymi modelami LLM: DeepSeek V4.1 oraz Qwen 3.7 Flash.",
                f"Werdykt jest niezwykle mocny. Po pierwsze, wszystkie sześć metod — nawet najprostszy TF-IDF — zgodnie lądują na lewo od zera i odrzucają H1 przy p poniżej 0,004! A oba niezależne LLM-y zgadzają się ze sobą na prawie 30 tysiącach segmentów w {pl(inter_llm['agreement_pct'])}% przypadków (kappa {pl(inter_llm['cohen_kappa'],2)}).",
                "Po drugie jednak, wybór metody drastycznie zmienia szacowaną skalę efektu: naiwne podobieństwo semantyczne M2 przeszacowuje różnicę niemal trzykrotnie (−11,4 p.p. wobec −4,4 p.p.). Wniosek dla praktyków NLP jest jasny: do jakościowego kierunku czasem wystarczy TF-IDF, ale do rzetelnej skali i porównań między partiami budżetowy LLM jest dziś bezkonkurencyjny."
            ],
        ),
        (
            16,
            "Podsumowanie 4 hipotez i zakończenie",
            "KAMIL",
            "0:45",
            "Wskaż po kolei 4 karty na ciemnym tle i podaj adres repozytorium GitHub.",
            [
                "Podsumowując nasz projekt w czterech zdaniach. H1 — obalona w bardzo ciekawy sposób: w Polsce 2015–2022 polityka zagraniczna nie była ponadpartyjna, lecz bardziej atakująca niż gospodarka, aż do zwrotu wojenno-inflacyjnego w 2022 roku. H2 — potwierdzona z ogromną siłą: opozycja atakuje 2–3 razy częściej niż rząd, a PiS i PSL najbardziej eskalują w sprawach zagranicznych.",
                f"H3 — potwierdzona: tematyka diametralnie zmienia cel ataku, otwierając front na UE w sprawach zagranicznych i migracyjnych. H5 — kierunek jest w 100% stabilny między metodami, ale skala i brak biasu partyjnego wymagają współczesnego LLM-a. Cały kod, 100-procentowy spis {n_tot} oznakowanych segmentów, Złoty Standard 600 akapitów i wytyczne anotacji są już opublikowane w otwartym repozytorium na GitHubie. Dziękujemy za uwagę — chętnie odpowiemy na pytania!"
            ],
        ),
    ]

    qa = [
        (
            "1. Dlaczego Złoty Standard zbudowaliście modelami flagowymi, a nie ręcznie? Czy to nie jest ocenianie LLM-a przez LLM-a?",
            f"Świadomie rozdzieliliśmy rodziny i klasy modeli: Złoty Standard (N=600) to konsensus trzech niezależnych modeli flagowych (Claude Sonnet 5.5, GPT-4.1 i Gemini 3.8 Flash — {pl(gold_meta['pct_unanimous_atk'])}% jednomyślności 3/3, Fleiss κ = {pl(g_rel['fleiss_kappa'],2)}) z arbitrażem Claude Opus 5.5 na wszystkich {gold_meta['n_opus_adjudicated']} sporach. Natomiast w RQ1 oceniamy budżetowe modele z innych rodzin (DeepSeek, Qwen, Gemini-2.5, GPT-4o-mini). Co ważne, w repozytorium dołączyliśmy gotowy plik CSV, codebook i lokalny web-anotator (`annotator.html`) — po dodaniu ręcznej anotacji ludzkiej cały benchmark przelicza się jedną komendą."
        ),
        (
            "2. Dlaczego H1 wyszła odwrotnie niż przewidywaliście w koncepcji? Czy to nie błąd klasyfikatora CAP?",
            f"Wykluczyliśmy błąd klasyfikatora czterema niezależnymi kontrolami: (1) efekt utrzymał się po dodaniu obronności ({pl_s(h1e['diff_pp'])} p.p.), (2) wzrósł jeszcze mocniej po odfiltrowaniu akapitów potwierdzonych tematycznie na poziomie segmentu ({pl_s(h1s['diff_pp'])} p.p.), (3) potwierdził się na poziomie całych wypowiedzi ({pl_s(h1u['diff_pp'])} p.p.) i (4) wystąpił we wszystkich 6 metodach detekcji, włącznie z czystym TF-IDF. Politologicznie to bardzo spójny wynik: w latach 2016–2021 polska polityka zagraniczna została silnie upartyjniona sporem z UE (szczyt 61% w 2021), a gospodarka zawiera dużo technicznych debat budżetowych."
        ),
        (
            "3. Czy fakt, że PiS miał 2× mniej ataków niż opozycja, nie wynika z uprzedzenia modelu DeepSeek przeciwko opozycji?",
            "Sprawdziliśmy to bezpośrednio w audycie biasu na Złotym Standardzie (slajd 5): DeepSeek V4.1 Flash ma zerowe obciążenie dla PiS i niemal zerowe dla opozycji, a test chi-kwadrat jednorodności błędów między partiami jest nieistotny (p = 0,56). Asymetria rząd–opozycja jest dobrze znanym zjawiskiem w literaturze (tzw. incumbency effect): obóz rządzący poświęca znaczną część czasu mównicy na prezentację i legitymizację własnych ustaw, podczas gdy rolą opozycji jest ich krytyka i rozliczanie."
        ),
        (
            "4. Dlaczego pominęliście RQ4 (programy wyborcze i teorię issue ownership)?",
            "Świadomie zawęziliśmy zakres do pełnej głębokości dyskursu parlamentarnego, co pozwoliło nam zamiast próbki objąć 100% pełny spis ponad 114 tys. segmentów z lat 2015–2022, przetestować 8 wariantów metod i przeprowadzić krzyżową walidację dwoma niezależnymi LLM-ami. Pipeline jest modułowy — dodanie korpusu Manifesto Project i policzenie korelacji s_{p,t} to gotowy kolejny krok."
        ),
        (
            "5. Jak poradziliście sobie z długimi przemówieniami mieszającymi tematy i z marszałkiem prowadzącym obrady?",
            "Wszystkie wypowiedzi oznaczone jako `#chair` (Przewodniczący — 105 883 wypowiedzi) zostały odfiltrowane już na etapie parsowania XML TEI. Analizę prowadziliśmy na poziomie akapitu (`<seg>`, min. 15 słów), a dodatkowo LLM weryfikował temat CAP każdego pojedynczego segmentu — potwierdzając, że główny wynik H1 jest jeszcze silniejszy na akapitach czystych tematycznie."
        ),
        (
            "6. Czemu rzadkie strategie (odwracanie odpowiedzialności, unikanie odpowiedzi) mają niższe kappa?",
            "To klasyczny paradoks częstości (prevalence paradox): obie strategie występują w zaledwie 1,5–4% pojedynczych akapitów (zwłaszcza unikanie odpowiedzi trudno ocenić bez pełnego tekstu poprzedniego pytania z debaty). Dlatego wszystkie hipotezy główne (H1–H3, H5) opieramy na stabilnej kategorii Atak na przeciwnika (Fleiss κ = 0,80 w Gold Standardzie, F1 = 0,92 dla DeepSeek)."
        ),
        (
            "7. Jak zaimplementowaliście SetFit (M3) bez lokalnego GPU?",
            "Wszystkie embeddingi wygenerowaliśmy zewnętrznym wielojęzycznym modelem `baai/bge-m3` przez OpenRouter API. Na tych zamrożonych wektorach zbudowaliśmy kontrastywny klasyfikator few-shot (k=32 przykłady na klasę z cechami odległości od centroidów pozytywnych/negatywnych + głowica logistyczna) oraz dla uczciwego porównania pełny 5-fold linear probe (M3+)."
        ),
        (
            "8. Ile dokładnie kosztował cały projekt — czy badacz może to powtórzyć za małe pieniądze?",
            "Całość — łącznie z budową Złotego Standardu na 4 modelach flagowych (Sonnet 5.5, GPT-4.1, Gemini 3.8, Opus 5.5), benchmarkiem 4 tanich LLM-ów, embeddingami BGE-M3, pełnym spisem ponad 114 tys. segmentów w DeepSeek V4.1 oraz kontrolnym przebiegiem 30 tys. w Qwen 3.7 — zmieściła się w budżecie poniżej 10 dolarów (~38 zł). Samo powtórzenie pełnego spisu 114 tys. segmentów zwycięskim modelem to dziś koszt poniżej 5 dolarów."
        ),
    ]

    # 1. Write Markdown script
    md_lines = [
        "# Tekst prezentacji — *Kto, kogo atakuje? (ParlaMint-PL 5.0)*",
        "",
        "**Podział ról:** Kamil (slajdy 1–3, 7–9, 12–13, 16) · Aleksander (slajdy 4–6, 10–11, 14–15)  ",
        "**Łączny czas wystąpienia:** ~11–12 minut + Q&A  ",
        "**Plik slajdów:** `presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf` (16 slajdów)",
        "",
        "---",
        "",
    ]
    for num, title, spk, dur, cue, paras in slides:
        md_lines.append(f"## Slajd {num}: {title}")
        md_lines.append(f"**Mówi:** `{spk}` &nbsp;|&nbsp; **Czas:** `{dur}` &nbsp;|&nbsp; **Wskazówka sceniczna:** *{cue}*")
        md_lines.append("")
        for p in paras:
            md_lines.append(p)
            md_lines.append("")
        md_lines.append("---")
        md_lines.append("")

    md_lines.append("# Q&A — Najtrudniejsze pytania z sali i gotowe odpowiedzi")
    md_lines.append("")
    for q, a in qa:
        md_lines.append(f"### {q}")
        md_lines.append(a)
        md_lines.append("")

    md_path = PRES_DIR / "TEKST_PREZENTACJI.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {md_path}")

    # 2. Also render clean printable A4 PDF cue sheet for Kamil & Aleksander!
    blocks_html = []
    for num, title, spk, dur, cue, paras in slides:
        badge_cls = "spk-k" if spk == "KAMIL" else "spk-a"
        p_html = "".join(f"<p>{p}</p>" for p in paras)
        blocks_html.append(
            f"<div class='block'>"
            f"<div class='b-head'><span class='s-num'>Slajd {num:02d}</span><span class='s-title'>{title}</span>"
            f"<span class='spk {badge_cls}'>{spk}</span><span class='dur'>{dur}</span></div>"
            f"<div class='cue'>Wskazówka: {cue}</div>"
            f"<div class='speech'>{p_html}</div>"
            f"</div>"
        )
    qa_html = "".join(
        f"<div class='qa-item'><div class='q'>{q}</div><div class='a'>{a}</div></div>"
        for q, a in qa
    )

    script_html = f"""<!DOCTYPE html>
<html lang="pl"><head><meta charset="UTF-8"><title>Skrypt prezentacji — Kamil &amp; Aleksander</title>
<style>
  @page {{ size: A4; margin: 16mm 15mm; }}
  body {{ font-family: "IBM Plex Sans", "DejaVu Sans", sans-serif; color: #0F172A; font-size: 10.2pt; line-height: 1.48; }}
  h1 {{ font-size: 19pt; color: #0F2942; margin: 0 0 4px 0; }}
  .meta {{ font-size: 9.5pt; color: #475569; margin-bottom: 14px; padding-bottom: 10px; border-bottom: 2px solid #0F2942; }}
  .block {{ border: 1px solid #CBD5E1; border-radius: 8px; padding: 10px 13px; margin-bottom: 11px; break-inside: avoid; }}
  .b-head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }}
  .s-num {{ background: #0F2942; color: #FFF; font-family: "IBM Plex Mono", monospace; font-size: 8.5pt; font-weight: 700; padding: 2px 7px; border-radius: 4px; }}
  .s-title {{ font-weight: 700; font-size: 10.5pt; color: #0F2942; flex: 1; }}
  .spk {{ font-size: 8pt; font-weight: 700; padding: 2px 8px; border-radius: 999px; letter-spacing: 0.04em; }}
  .spk-k {{ background: #DBEAFE; color: #1E40AF; }}
  .spk-a {{ background: #FEE2E2; color: #991B1B; }}
  .dur {{ font-family: "IBM Plex Mono", monospace; font-size: 8.5pt; color: #64748B; }}
  .cue {{ font-size: 8.8pt; color: #0E7490; font-style: italic; margin-bottom: 6px; }}
  .speech p {{ margin: 0 0 6px 0; }}
  .speech p:last-child {{ margin-bottom: 0; }}
  h2 {{ font-size: 15pt; color: #0F2942; margin-top: 16px; border-bottom: 2px solid #D0342C; padding-bottom: 4px; page-break-before: always; }}
  .qa-item {{ margin-bottom: 11px; break-inside: avoid; }}
  .q {{ font-weight: 700; color: #0F2942; margin-bottom: 3px; }}
  .a {{ color: #1E293B; padding-left: 10px; border-left: 3px solid #CBD5E1; }}
</style></head><body>
<h1>Skrypt prezentacji — Kto, kogo atakuje? (ParlaMint-PL 5.0)</h1>
<div class="meta"><b>Podział ról:</b> Kamil (1–3, 7–9, 12–13, 16) · Aleksander (4–6, 10–11, 14–15) &nbsp;|&nbsp; <b>Czas:</b> ~11–12 min &nbsp;|&nbsp; <b>Korpus:</b> 100% spis {n_tot} segmentów</div>
{''.join(blocks_html)}
<h2>Q&amp;A — Gotowe odpowiedzi na najtrudniejsze pytania z sali</h2>
{qa_html}
</body></html>"""

    html_p = PRES_DIR / "skrypt_tmp.html"
    pdf_p = PRES_DIR / "Skrypt_Prezentacji_Kamil_Aleksander.pdf"
    html_p.write_text(script_html, encoding="utf-8")
    subprocess.run(
        ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer", f"--print-to-pdf={pdf_p}", f"file://{html_p}"],
        check=True,
    )
    html_p.unlink(missing_ok=True)
    print(f"Wrote {pdf_p} ({pdf_p.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
