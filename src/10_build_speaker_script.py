#!/usr/bin/env python3
"""
Step 10 (v3 — Clean, Natural, Articulate Spoken Polish):
Balanced presentation script for university seminar / defense:
- Zero stiff AI essay phrasing, zero juvenile slang.
- Reads smoothly aloud word-for-word, like a sharp, confident presenter explaining real work.
Outputs:
  - presentation/TEKST_PREZENTACJI.md
  - presentation/Skrypt_Prezentacji_Kamil_Aleksander.pdf
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRES_DIR = ROOT / "presentation"

SLIDES = [
    (
        1,
        "Okładka — Kto, kogo atakuje?",
        "0:30",
        "Spokojny, pewny start.",
        [
            "Dzień dobry. W naszym projekcie z Kamilem postanowiliśmy sprawdzić na twardych danych, jak naprawdę wygląda dyskurs w polskim parlamencie — kto najczęściej atakuje przeciwników, w jakich tematach i dokładnie kogo bierze na cel.",
            "Zamiast opierać się na wrażeniu z krótkich urywków w mediach, przeanalizowaliśmy wszystkie merytoryczne akapity z obrad Sejmu i Senatu z lat 2015–2022 w sześciu kluczowych tematach — łącznie prawie sto piętnaście tysięcy fragmentów.",
        ],
    ),
    (
        2,
        "Pytania badawcze (RQ1–RQ3)",
        "0:45",
        "Wskaż po kolei trzy kolumny na ekranie.",
        [
            "Cały projekt podzieliliśmy na trzy pytania badawcze. Od razu dodam, że z pierwotnego opisu świadomie odpuściliśmy RQ4, czyli analizę programów wyborczych, żeby w zamian zejść głębiej w same obrady parlamentarne.",
            "Pierwsze pytanie jest metodologiczne: które metody NLP — od prostego TF-IDF, przez embeddingi i SetFit, aż po tanie modele językowe — najlepiej wykrywają strategie komunikacyjne w języku polskim, i czy ich błędy rozkładają się równo między partiami.",
            "Drugie pytanie dotyczy samej polityki: czy partie częściej atakują przeciwników w wypowiedziach o gospodarce, czy o polityce zagranicznej — i czy u wszystkich partii wygląda to tak samo. Intuicja była prosta: gospodarka dotyka codziennych spraw wyborców, a polityka zagraniczna powinna być bardziej ponadpartyjna. Zaraz pokażemy, co wyszło w danych.",
            "I trzecie pytanie: kto dokładnie kogo atakuje, jak zmieniają się cele ataków między tematami oraz jakimi charakterystycznymi słowami posługuje się każda partia.",
        ],
    ),
    (
        3,
        "Dane, 7 strategii i próba złota (N = 600)",
        "0:55",
        "Przejdź wzrokiem po lejku u góry, na koniec wskaż dolny pasek o próbie złotej.",
        [
            "Jako danych użyliśmy bazy ParlaMint-PL 5.0 — to otwarty zbiór transkrypcji z obrad polskiego Sejmu i Senatu z lat 2015–2022, łącznie ponad dwieście dwadzieścia osiem tysięcy wystąpień.",
            "Na starcie odfiltrowaliśmy marszałków prowadzących obrady, bo komunikaty porządkowe nie wnoszą treści politycznej, a same przemówienia rozbiliśmy na pojedyncze akapity. Dzięki temu w jednym fragmencie nie mieszają się różne tematy.",
            "Dla sześciu głównych klubów i sześciu grup tematycznych wyszło dokładnie sto czternaście tysięcy pięćset dziewięćdziesiąt cztery akapity. Zamiast losować małą próbkę, przeanalizowaliśmy je wszystkie — plus osobno wyodrębniliśmy po słowach kluczowych czterysta czterdzieści pięć fragmentów o bezdomności jako studium przypadku.",
            "W każdym akapicie szukamy wieloetykietowo siedmiu strategii: przede wszystkim ataku na przeciwnika, ale też odwołania do emocji, do autorytetu, podziału my kontra oni, odwracania odpowiedzialności, unikania odpowiedzi oraz legitymizacji własnych działań.",
            "Żeby rzetelnie ocenić różne metody, zbudowaliśmy próbę złotą na sześciuset warstwowo wylosowanych akapitach. Osobno oceniły ją trzy duże modele z różnych laboratoriów — Claude Sonnet, GPT-4.1 i Gemini. W prawie osiemdziesięciu pięciu procentach cała trójka była w pełni zgodna, z Fleiss kappa równym zero osiemdziesiąt, a dziewięćdziesiąt pięć spornych przykładów rozstrzygnął dodatkowo Claude Opus.",
        ],
    ),
    (
        4,
        "RQ1 — Skuteczność i koszt metod",
        "0:45",
        "Porównaj szare paski u góry z czerwonym paskiem DeepSeeka.",
        [
            "Zobaczmy najpierw wyniki metodologiczne na tej próbie sześciuset akapitów. Wszystkie modele uruchomiliśmy przez zewnętrzne API, bez użycia lokalnego GPU.",
            "U góry, na szaro, mamy klasyczne podejścia: TF-IDF z regresją logistyczną daje F1 na poziomie zero sześćdziesiąt osiem, podobieństwo semantyczne na embeddingach BGE-M3 dochodzi do zero siedemdziesiąt trzy, a pełny klasyfikator liniowy na embeddingach do zero siedemdziesiąt pięć. W debatach sejmowych jest sporo ironii i pytań retorycznych, na których te metody po prostu się gubią.",
            "Z kolei budżetowy model językowy — DeepSeek V4.1 Flash, zaznaczony na czerwono — osiąga F1 równe zero dziewięćdziesiąt dwa i kappa zero osiemdziesiąt sześć, a średnio na wszystkich siedmiu strategiach zero siedemdziesiąt siedem. Co ważne, jako jedyny tani model poprawnie odróżnia atak na rząd od ataku na PiS jako partię — prawie osiemdziesiąt procent ścisłej trafności wobec dwudziestu kilku procent u pozostałych modeli.",
            "Koszt jest przy tym symboliczny: czterdzieści sześć centów za dziesięć tysięcy akapitów, czyli oznaczenie całych stu piętnastu tysięcy fragmentów kosztowało niecałe pięć dolarów.",
        ],
    ),
    (
        5,
        "RQ1 — Stronniczość błędów między partiami",
        "0:50",
        "Wskaż zielony pas po środku, potem niebieskie punkty (PiS) po prawej i pomarańczowe (Opozycja) po lewej.",
        [
            "Samo F1 nie pokazuje jednak pełnego obrazu. Sprawdziliśmy też, czy błędy poszczególnych metod rozkładają się po równo między koalicją rządzącą a opozycją — i tu widać dwa bardzo wyraźne skrzywienia.",
            "Niebieskie punkty to PiS, pomarańczowe to opozycja, a zielony pas na środku oznacza brak systematycznego obciążenia.",
            "W górnej części wykresu proste metody — TF-IDF, embeddingi i SetFit — wyraźnie zawyżają liczbę ataków po stronie PiS, od prawie siedmiu do ponad dwudziestu jeden punktów procentowych. Dzieje się tak dlatego, że mylą stanowczą, emocjonalną obronę własnych ustaw z atakiem na przeciwnika.",
            "Na dole mamy odwrotny efekt: GPT-4o-mini i Gemini Flash-Lite są zbyt zachowawcze. Często pomijają ironiczną krytykę i pytania retoryczne posłów opozycji, przez co zaniżają jej ataki o około czternaście punktów procentowych.",
            "Tylko DeepSeek trafia obiema kropkami w zieloną strefę neutralną, bez statystycznie istotnej różnicy błędów między partiami. Dlatego wybraliśmy go do oznaczenia całego zbioru.",
        ],
    ),
    (
        6,
        "RQ2 / H1 — Główna hipoteza upada",
        "0:45",
        "Zatrzymaj się chwilę przy liczbach 44,1% vs 48,6%, potem wskaż 4 testy poniżej.",
        [
            "Mając sprawdzone narzędzie, przetestowaliśmy naszą główną hipotezę H1 — że partie częściej atakują w gospodarce niż w polityce zagranicznej.",
            "Wynik okazał się dokładnie odwrotny. W gospodarce atak pojawia się w czterdziestu czterech przecinek jeden procenta akapitów, natomiast w polityce zagranicznej w czterdziestu ośmiu przecinek sześć — czyli o cztery i pół punktu procentowego częściej.",
            "Żeby wykluczyć przypadek albo artefakt klasyfikacji tematów, sprawdziliśmy ten wynik na cztery sposoby, które widać w dolnej ramce. Po włączeniu obronności do polityki zagranicznej różnica nadal wynosi minus dwa przecinek dziewięć punktu. Kiedy zostawimy tylko akapity z tematem potwierdzonym indywidualnie na poziomie paragrafu, różnica rośnie do minus sześciu przecinek sześć punktu. Na poziomie całych wypowiedzi efekt dalej się utrzymuje, podobnie w regresji logistycznej z kontrolą partii, roku i izby. Hipoteza H1 została więc jednoznacznie odrzucona.",
        ],
    ),
    (
        7,
        "Dynamika w czasie (2015–2022)",
        "0:45",
        "Wskaż okres 2016–2021, szczyt w 2021 oraz przecięcie linii w 2022.",
        [
            "Dlaczego tak wyszło? Bardzo dobrze wyjaśnia to rozkład rok po roku.",
            "Między 2016 a 2021 rokiem turkusowa linia polityki zagranicznej niemal cały czas utrzymuje się nad gospodarką. W tamtym okresie debaty zagraniczne w Sejmie rzadko dotyczyły neutralnej dyplomacji — dominowały ostre spory z instytucjami unijnymi o praworządność, TSUE i środki z KPO. Szczyt przypada na rok 2021, kiedy doszedł jeszcze kryzys na granicy z Białorusią: polityka zagraniczna przekroczyła wtedy sześćdziesiąt jeden procent, a migracje pięćdziesiąt trzy.",
            "Ciekawy zwrot widać w ostatnim roku, 2022. Po wybuchu wojny w Ukrainie ataki w polityce zagranicznej wyraźnie spadają — z prawie sześćdziesięciu dwóch do pięćdziesięciu jeden procent. Jednocześnie wysoka inflacja i debaty o Polskim Ładzie wywindowały gospodarkę na pięćdziesiąt sześć procent, i dopiero wtedy obie linie się przecięły.",
        ],
    ),
    (
        8,
        "RQ2 / H2 — Mapa cieplna: Partia × Temat",
        "0:45",
        "Pokaż gradient od Konfederacji na górze do PiS na dole.",
        [
            "Przejdźmy do hipotezy H2 — jak ten wzorzec różni się między partiami. Na mapie cieplnej kluby są ułożone od najbardziej konfrontacyjnego na górze do najmniej konfrontacyjnego na dole.",
            "Najbardziej rzuca się w oczy podział na rząd i opozycję. PiS atakuje dwa do trzech razy rzadziej niż kluby opozycyjne — między osiemnastoma a trzydziestoma czterema procentami. To naturalna asymetria roli: obóz rządzący spędza sporo czasu na prezentowaniu i obronie własnych projektów, podczas gdy opozycja koncentruje się na ich krytyce.",
            "Na górze tabeli wyraźnie odstaje Konfederacja, która w każdym temacie utrzymuje się między sześćdziesięcioma siedmioma a siedemdziesięcioma dziewięcioma procentami. Widać też wyraźne różnice tematyczne u konkretnych klubów — na przykład wysoki poziom ataków KO i PSL w obronności, przy bardzo spokojnym tonie PSL i Kukiz'15 w migracjach. Test interakcji potwierdza hipotezę H2 z bardzo wysoką istotnością.",
        ],
    ),
    (
        9,
        "RQ2 / H2 — Różnica Gospodarka vs Polityka zagraniczna per partia",
        "0:35",
        "Wskaż paski KP-PSL i PiS w lewo oraz pasek Lewicy w prawo.",
        [
            "Jeśli dla każdej partii z osobna policzymy różnicę między gospodarką a polityką zagraniczną, widać dokładnie, kto odpowiada za odwrócenie H1.",
            "Największą różnicę widać u KP-PSL — prawie trzynaście punktów procentowych na rzecz polityki zagranicznej — oraz u rządzącego PiS, prawie jedenaście punktów. W gospodarce PiS atakuje stosunkowo rzadko, w dwudziestu trzech procentach akapitów, ale w sprawach zagranicznych skacze do ponad trzydziestu czterech procent.",
            "Odwrotny profil ma Lewica: to jedyna większa partia w Polsce, która zgodnie z pierwotną intuicją częściej atakuje w gospodarce niż w polityce zagranicznej — sześćdziesiąt trzy do pięćdziesięciu dziewięciu procent.",
        ],
    ),
    (
        10,
        "Wszystkie 7 strategii komunikacyjnych",
        "0:40",
        "Pokaż pierwszą kolumnę (Atak maleje w dół) i drugą (Legitymizacja rośnie w dół).",
        [
            "Sprawdziliśmy też pytanie pomocnicze: jakich strategii używają politycy w tematach, w których rzadziej atakują?",
            "W tej macierzy tematy są posortowane malejąco według odsetka ataków w pierwszej kolumnie. Kiedy spojrzymy na drugą kolumnę obok — legitymizację działań — widać wyraźną zamianę: im mniej ataku, tym więcej uzasadniania własnych rozwiązań jako potrzebnych i słusznych. W migracjach i bezdomności sięga to ponad czterdziestu dwóch procent.",
            "Widać też różnicę stylu między dwoma głównymi tematami: gospodarka częściej opiera się na odwołaniach do autorytetów i twardych danych, prawie dwadzieścia dziewięć procent, natomiast polityka zagraniczna wyraźnie prowadzi w emocjach oraz polaryzującym podziale my kontra oni.",
        ],
    ),
    (
        11,
        "Studium przypadku — Bezdomność (N = 445)",
        "0:40",
        "Wskaż 74% po prawej i czerwony słupek na wykresie po lewej.",
        [
            "Krótko o naszym studium przypadku, czyli bezdomności — wyodrębniliśmy wszystkie czterysta czterdzieści pięć akapitów na ten temat w całym zbiorze.",
            "Pierwsza ważna obserwacja jest techniczna: aż siedemdziesiąt cztery procent wypowiedzi o bezdomności w ogóle nie trafia do kategorii Mieszkalnictwo w klasyfikatorze tematycznym, bo pojawia się w debatach o pomocy społecznej albo prawie. Gdyby nie wyszukiwanie po słowach kluczowych, stracilibyśmy trzy czwarte materiału.",
            "Merytorycznie bezdomność okazuje się najmniej konfrontacyjnym tematem ze wszystkich badanych: atak występuje tu w niecałych dwudziestu pięciu procentach akapitów, czyli prawie dwa razy rzadziej niż w polityce zagranicznej. Dominują legitymizacja, autorytet i emocje nastawione na empatię — choć oczywiście, jak pokazuje cytat po prawej, zdarzają się i ostre zarzuty wobec rządu.",
        ],
    ),
    (
        12,
        "RQ3 — Sieci „kto kogo atakuje”",
        "0:50",
        "Porównaj lewy graf (Gospodarka) z prawym (pojawia się węzeł UE / Zagranica).",
        [
            "Przechodzimy do trzeciego pytania — kto kogo atakuje. Po lewej mamy gospodarkę, po prawej politykę zagraniczną. Każda strzałka pokazuje procent ataków danej partii skierowanych w konkretny cel, a nazwiska polityków mapowaliśmy automatycznie na partie na podstawie metadanych ParlaMint.",
            "W gospodarce układ jest bardzo jednorodny: wszystkie kluby opozycji kierują od siedemdziesięciu pięciu do dziewięćdziesięciu pięciu procent swoich ataków w rząd i PiS. Z kolei PiS odpowiada głównie atakami na opozycję jako całość, na poprzednie rządy oraz bezpośrednio na KO.",
            "W polityce zagranicznej obraz wyraźnie się zmienia — pośrodku pojawia się duży nowy cel: Unia Europejska i instytucje zagraniczne. Dla PiS to aż trzydzieści sześć procent wszystkich ataków w tym temacie, dla Konfederacji dwadzieścia cztery procent, a nawet u Lewicy jedenaście. Opozycja nadal kieruje większość krytyki w stronę rządu, więc w tym samym temacie obie strony spierają się wobec zupełnie innych adresatów.",
        ],
    ),
    (
        13,
        "RQ3 / H3 — Cele ataków we wszystkich tematach i Top 6",
        "0:40",
        "Wskaż jasnoniebieski pas UE w Migracjach i PZ, potem tabelę Top 6 po prawej.",
        [
            "Po lewej widać ten sam rozkład celów dla wszystkich sześciu tematów razem. Udział celu Unia Europejska i zagranica w gospodarce to zaledwie jeden przecinek trzy procenta, podczas gdy w polityce zagranicznej i migracjach rośnie do siedemnastu–osiemnastu procent. Hipoteza H3, że cel ataku zależy od tematu, jest więc silnie potwierdzona.",
            "Po prawej zestawiliśmy sześć najczęściej imiennie wskazywanych celów w całym zbiorze: na pierwszym miejscu premier Mateusz Morawiecki z prawie tysiącem dwustu wzmiankami, dalej PiS jako partia, PO, a na czwartym miejscu Antoni Macierewicz, na którym mocno skupiała się krytyka w debatach o obronności.",
        ],
    ),
    (
        14,
        "Fightin' Words — Słownictwo ataków",
        "0:40",
        "Wskaż po 2–3 charakterystyczne słowa w panelach poszczególnych partii.",
        [
            "Żeby sprawdzić nie tylko kierunek, ale i język samych ataków, policzyliśmy wskaźnik Fightin' Words wyłącznie na akapitach z atakiem — pokazuje on słowa najbardziej charakterystyczne dla danej partii na tle reszty parlamentu.",
            "Ten profil bardzo dobrze oddaje realne osie sporu każdej formacji: u PiS dominują odniesienia do Platformy, PSL, poprzednich rządów i Unii Europejskiej; u KO — PiS, finanse, pieniądze, SKOK i podatki; u Lewicy — covid, zdrowie, pandemia, prawa Polek i pracownicy; u PSL — rolnicy oraz Macierewicz; u Konfederacji — podatki, imigranci i socjalizm; a u Kukiz'15 — VAT, podatki, urzędy i spółdzielnie.",
            "To też dobry test jakości naszej klasyfikacji — wyraźnie widać, że model uchwycił realny podział tematyczny i retoryczny, a nie przypadkowy szum.",
        ],
    ),
    (
        15,
        "H5 — Stabilność wniosku między metodami",
        "0:45",
        "Wskaż, że wszystkie 6 punktów leży na lewo od zera, i zaznacz odstający pomarańczowy wynik M2.",
        [
            "Na koniec wróciliśmy do metodologii i hipotezy H5: czy obalenie H1 nie zależy przypadkiem od tego, jaki model wybraliśmy?",
            "Oceniliśmy dokładnie tę samą próbę blisko trzydziestu tysięcy akapitów wszystkimi sześcioma metodami, w tym drugim niezależnym modelem językowym — Qwenem, który zgodził się z DeepSeekiem w prawie dziewięćdziesięciu procentach przypadków.",
            "Jak widać na wykresie, wszystkie sześć metod ląduje po lewej stronie linii zera — nawet najprostszy TF-IDF daje ten sam kierunek przy pełnej istotności statystycznej. Kierunek wniosku jest więc bardzo stabilny.",
            "Widać jednak wyraźną różnicę w skali: podobieństwo semantyczne M2 przeszacowuje efekt ponad dwuipółkrotnie, dając minus jedenaście punktów zamiast czterech i pół. Praktyczny wniosek jest taki, że do samego kierunku czasem wystarczą proste metody, ale do rzetelnego pomiaru skali i porównań między partiami współczesny tani LLM daje nieporównywalnie wyższą jakość.",
        ],
    ),
    (
        16,
        "Podsumowanie i wnioski końcowe",
        "0:40",
        "Przejdź krótko przez 4 karty i wskaż link do repozytorium GitHub.",
        [
            "Podsumowując cztery główne wnioski z badania. Po pierwsze, H1 upadła w ciekawy sposób: w latach 2015–2022 polska polityka zagraniczna była bardziej konfrontacyjna niż gospodarka, aż do zwrotu w 2022 roku po wybuchu wojny i wzroście inflacji.",
            "Po drugie, H2 się potwierdziła: opozycja atakuje dwa do trzech razy częściej niż rząd, partie mają wyraźnie różne profile tematyczne, a bezdomność okazała się najspokojniejszym tematem w całym zbiorze.",
            "Po trzecie, H3 również się potwierdziła: w gospodarce spór toczy się niemal wyłącznie wokół rządu, natomiast w polityce zagranicznej i migracjach dużym celem staje się Unia Europejska. I po czwarte, w H5 kierunek wniosku okazał się w pełni stabilny między metodami, choć tylko budżetowy LLM zachował poprawną skalę i brak stronniczości partyjnej.",
            "Cały kod, oznaczone dane dla prawie stu piętnastu tysięcy akapitów, próba złota oraz wytyczne są udostępnione na publicznym GitHubie — adres macie w prawym dolnym rogu. Dziękujemy za uwagę i chętnie odpowiemy na pytania.",
        ],
    ),
]

QA = [
    (
        "1. Dlaczego próba złota została zbudowana modelami, a nie ręcznie? Czy to nie jest ocenianie LLM-a przez LLM-a?",
        "Świadomie rozdzieliliśmy zarówno dostawców, jak i klasę modeli. Próbę złotą (600 przykładów) stworzył niezależny komitet trzech dużych modeli flagowych — Claude Sonnet 5.5, GPT-4.1 i Gemini 3.8 Flash (84,8% pełnej zgody 3/3, Fleiss kappa 0,80) — ze sporami rozstrzyganymi przez Claude Opus 5.5. Z kolei w RQ1 ocenialiśmy budżetowe modele innych rodzin (DeepSeek, Qwen) oraz metody klasyczne i embeddingi. Dodatkowo w repozytorium dołączyliśmy gotowe narzędzie webowe (annotator.html) i jeden skrypt, który po dodaniu ręcznej anotacji automatycznie przelicza cały benchmark."
    ),
    (
        "2. Dlaczego H1 wyszła odwrotnie niż zakładaliście? Czy to nie błąd przypisania tematów CAP?",
        "Sprawdziliśmy to czterema niezależnymi testami odporności: (1) efekt utrzymał się po dodaniu obronności (−2,9 p.p.), (2) wzrósł do −6,6 p.p. po odfiltrowaniu akapitów z tematem potwierdzonym na poziomie pojedynczego paragrafu, (3) utrzymał się po agregacji do całych wystąpień (−2,0 p.p.) i (4) wystąpił we wszystkich 6 metodach, włącznie z TF-IDF. Merytorycznie ma to proste wyjaśnienie: w latach 2016–2021 polityka zagraniczna w Sejmie była mocno upartyjniona sporem z UE, podczas gdy gospodarka obejmuje dużą liczbę technicznych debat budżetowych."
    ),
    (
        "3. Czy mniejsza liczba ataków PiS (2–3× mniej niż opozycja) nie wynika z biasu modelu?",
        "Właśnie po to zrobiliśmy audyt biasu na slajdzie 5. Na próbie złotej DeepSeek V4.1 Flash ma minimalne, symetryczne odchylenie dla obu stron (+1,9 p.p. PiS, +1,1 p.p. opozycja), a test chi-kwadrat jednorodności błędów między partiami jest nieistotny (p = 0,56). Sama różnica to dobrze opisany w politologii efekt partii rządzącej: rząd poświęca dużą część czasu na prezentację i obronę ustaw, a opozycja przede wszystkim je rozlicza."
    ),
    (
        "4. Dlaczego pominęliście RQ4 (programy wyborcze)?",
        "Świadomie zawęziliśmy zakres do samego dyskursu parlamentarnego, dzięki czemu zamiast niewielkiej próbki objęliśmy 100% wszystkich merytorycznych akapitów z lat 2015–2022 (114 960 segmentów), porównaliśmy 8 metod i zrobiliśmy kontrolę krzyżową drugim LLM-em. Pipeline jest modułowy — dołączenie programów z Manifesto Project to gotowy kolejny krok."
    ),
    (
        "5. Jak poradziliście sobie z marszałkami i długimi wystąpieniami łączącymi kilka tematów?",
        "Wypowiedzi marszałków (ponad 105 tys. wystąpień oznaczonych jako #chair) usunęliśmy już przy parsowaniu plików XML. Przemówienia podzieliliśmy na pojedyncze akapity (min. 15 słów), a przy klasyfikacji model dodatkowo weryfikował temat każdego akapitu osobno."
    ),
    (
        "6. Dlaczego rzadkie strategie (unikanie odpowiedzi, odwracanie odpowiedzialności) mają niższą zgodność?",
        "Występują tylko w 1,5–5% pojedynczych akapitów, a szczególnie unikanie odpowiedzi trudno jednoznacznie ocenić bez pełnego kontekstu poprzedniego pytania. Dlatego główne hipotezy (H1–H3, H5) opieramy na bardzo stabilnej kategorii ataku na przeciwnika (Fleiss kappa 0,80 w próbie złotej, F1 = 0,92 dla DeepSeeka)."
    ),
    (
        "7. Jak zaimplementowaliście SetFit (M3) bez lokalnego GPU?",
        "Embeddingi wygenerowaliśmy zewnętrznym wielojęzycznym modelem BGE-M3 przez API OpenRoutera. Na tych zamrożonych wektorach zbudowaliśmy kontrastywny klasyfikator few-shot (32 przykłady na klasę z cechami podobieństwa do centroidów + regresja logistyczna), a do porównania również pełny 5-fold linear probe (M3+)."
    ),
    (
        "8. Ile kosztowało uruchomienie całego projektu?",
        "Całość — budowa próby złotej na 4 modelach flagowych, benchmark 4 modeli budżetowych, embeddingi BGE-M3 dla 30 tys. akapitów, kontrolny przebieg Qwen 3.7 oraz pełny spis 114 960 akapitów w DeepSeeku — kosztowała łącznie 9,12 dolara. Samo powtórzenie pełnego spisu zwycięskim modelem to niecałe 5 dolarów."
    ),
]


def main():
    md = [
        "# Skrypt do prezentacji — *Kto, kogo atakuje? (ParlaMint-PL 5.0)*",
        "",
        "**Styl:** naturalny język mówiony na prezentację / seminarium (czytelny 1:1 bez sztucznego tonu i bez slangu)  ",
        "**Łączny czas:** ok. 11 minut + Q&A  ",
        "**Slajdy:** `presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf` (16 slajdów)",
        "",
        "---",
        "",
    ]
    for num, title, dur, cue, paras in SLIDES:
        md.append(f"## Slajd {num} — {title} `({dur})`")
        md.append(f"*{cue}*")
        md.append("")
        for p in paras:
            md.append(p)
            md.append("")
        md.append("---")
        md.append("")

    md.append("# Q&A — Odpowiedzi na możliwe pytania z sali")
    md.append("")
    for q, a in QA:
        md.append(f"### {q}")
        md.append(a)
        md.append("")

    md_path = PRES_DIR / "TEKST_PREZENTACJI.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {md_path}")

    blocks = []
    for num, title, dur, cue, paras in SLIDES:
        ps = "".join(f"<p>{p}</p>" for p in paras)
        blocks.append(
            f"<div class='card'>"
            f"<div class='chead'><span class='num'>Slajd {num:02d}</span><span class='title'>{title}</span><span class='dur'>{dur}</span></div>"
            f"<div class='cue'>{cue}</div>"
            f"<div class='txt'>{ps}</div>"
            f"</div>"
        )
    qas = "".join(f"<div class='qa'><div class='q'>{q}</div><div class='a'>{a}</div></div>" for q, a in QA)

    html_doc = f"""<!DOCTYPE html>
<html lang="pl"><head><meta charset="UTF-8"><title>Skrypt prezentacji — Kto, kogo atakuje?</title>
<style>
  @page {{ size: A4; margin: 15mm 15mm; }}
  body {{ font-family: "IBM Plex Sans", "DejaVu Sans", sans-serif; color: #0F172A; font-size: 10.8pt; line-height: 1.54; }}
  h1 {{ font-size: 18pt; color: #0F2942; margin: 0 0 4px 0; }}
  .sub {{ font-size: 9.8pt; color: #475569; margin-bottom: 14px; padding-bottom: 8px; border-bottom: 2.5px solid #0F2942; }}
  .card {{ border: 1px solid #CBD5E1; border-left: 4px solid #0F2942; border-radius: 0 8px 8px 0; padding: 10px 14px; margin-bottom: 11px; break-inside: avoid; }}
  .chead {{ display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }}
  .num {{ background: #0F2942; color: #FFF; font-family: "IBM Plex Mono", monospace; font-size: 9pt; font-weight: 700; padding: 2px 8px; border-radius: 4px; }}
  .title {{ font-weight: 700; font-size: 10.8pt; color: #0F2942; flex: 1; }}
  .dur {{ font-family: "IBM Plex Mono", monospace; font-size: 9pt; color: #64748B; }}
  .cue {{ font-size: 9pt; color: #0E7490; font-style: italic; margin-bottom: 7px; }}
  .txt p {{ margin: 0 0 7px 0; }}
  .txt p:last-child {{ margin-bottom: 0; }}
  h2 {{ font-size: 15pt; color: #0F2942; margin-top: 12px; border-bottom: 2px solid #D0342C; padding-bottom: 4px; page-break-before: always; }}
  .qa {{ margin-bottom: 12px; break-inside: avoid; }}
  .q {{ font-weight: 700; color: #0F2942; margin-bottom: 3px; }}
  .a {{ padding-left: 10px; border-left: 3px solid #CBD5E1; color: #1E293B; }}
</style></head><body>
<h1>Skrypt do prezentacji — Kto, kogo atakuje? (ParlaMint-PL 5.0)</h1>
<div class="sub">Naturalny język mówiony · 16 slajdów · ok. 11 minut + Q&amp;A</div>
{''.join(blocks)}
<h2>Q&amp;A — Odpowiedzi na możliwe pytania z sali</h2>
{qas}
</body></html>"""

    tmp_html = PRES_DIR / "skrypt_tmp.html"
    pdf_path = PRES_DIR / "Skrypt_Prezentacji_Kamil_Aleksander.pdf"
    tmp_html.write_text(html_doc, encoding="utf-8")
    subprocess.run(
        [
            "google-chrome",
            "--headless",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{tmp_html}",
        ],
        check=True,
    )
    tmp_html.unlink(missing_ok=True)
    print(f"Wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
