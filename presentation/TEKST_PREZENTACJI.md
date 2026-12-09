# Tekst prezentacji — *Kto, kogo atakuje? (ParlaMint-PL 5.0)*

**Podział ról:** Kamil (slajdy 1–3, 7–9, 12–13, 16) · Aleksander (slajdy 4–6, 10–11, 14–15)  
**Łączny czas wystąpienia:** ~11–12 minut + Q&A  
**Plik slajdów:** `presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf` (16 slajdów)

---

## Slajd 1: Strona tytułowa — Kto, kogo atakuje?
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:35` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Pokaż liczby u dołu ekranu, uśmiechnij się i zacznij z energią.*

Dzień dobry państwu. Każdy z nas, oglądając obrady Sejmu, ma intuicję, że polscy politycy głównie się atakują. My postanowiliśmy zamienić tę intuicję w twarde liczby — i sprawdzić, kto atakuje najczęściej, na jakich tematach i dokładnie kogo bierze na celownik.

Przeanalizowaliśmy 100 procent merytorycznych wystąpień Sejmu i Senatu z korpusu ParlaMint-PL 5.0 z lat 2015–2022: dokładnie 114 960 akapitów wszystkich sześciu głównych klubów parlamentarnych w sześciu kluczowych obszarach tematycznych plus pełny spis wypowiedzi o bezdomności.

---

## Slajd 2: Trzy pytania badawcze (RQ1–RQ3)
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż kolejno trzy kolumny: RQ1 (metody), RQ2 (tematy), RQ3 (kto kogo).*

Nasz projekt łączy dwa światy: metody NLP i politologię obliczeniową. Zgodnie z zakresem tej fazy skupiliśmy się w całości na debacie parlamentarnej — bez analizy programów wyborczych RQ4 — żeby zejść maksymalnie głęboko w dane sejmowe.

Mamy trzy pytania. Po pierwsze, RQ1: która metoda NLP — od prostego TF-IDF, przez embeddingi i SetFit, po tanie modele językowe — najlepiej rozpoznaje strategie komunikacyjne, i czy jej błędy nie faworyzują którejś z partii? Po drugie, RQ2: czy partie częściej atakują w gospodarce niż w polityce zagranicznej? Po trzecie, RQ3: kto kogo atakuje i jak zmienia się cel ataku w zależności od tematu.

---

## Slajd 3: Dane, 7 strategii i Złoty Standard (N = 600)
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:55` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejdź wzrokiem po lejku od lewej do prawej, potem zatrzymaj się na zielonym pasku na dole.*

Zaczęliśmy od pełnego korpusu ParlaMint-PL 5.0 — 228 tysięcy wypowiedzi, czyli ponad 633 tysiące akapitów po usunięciu prowadzących obrady marszałków. Jednostką analizy jest pojedynczy akapit, żeby uniknąć mieszania tematów w długich przemówieniach. W sześciu głównych klubach i sześciu grupach tematycznych CAP daje to dokładnie 114 594 segmenty — i wszystkie, co do jednego, oznakowaliśmy, bez błędu próbkowania, dodając pełne 445 segmentów o bezdomności.

W każdym akapicie wykrywamy wieloetykietowo siedem strategii: od głównego ataku na przeciwnika, przez emocje, autorytet, podział my kontra oni, odwracanie odpowiedzialności i unikanie odpowiedzi, po legitymizację działań. Do ewaluacji metod zbudowaliśmy niezależny Złoty Standard na 600 warstwowo wylosowanych segmentach: oceniły je osobno trzy modele flagowe trzech różnych laboratoriów — Claude Sonnet 5.5, GPT-4.1 i Gemini 3.8 Flash. Osiągnęły aż 84,8% jednomyślności 3 na 3 (Fleiss kappa 0,80, Krippendorff alfa 0,80), a wszystkie 95 przypadków spornych rozstrzygnął dodatkowo Claude Opus 5.5 z pisemnym uzasadnieniem.

---

## Slajd 4: RQ1 — Skuteczność i koszt metod (M1–M4)
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:55` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie głosu. Wskaż czerwony pasek DeepSeek V4.1 Flash i porównaj z szarymi paskami M1–M3.*

Przejdźmy do wyników metodologicznych. Na wykresie widzicie osiem metod ocenionych na naszym Złotym Standardzie — wszystkie uruchomione bez obciążania lokalnego GPU, przez zewnętrzne API.

Przepaść jakościowa jest gigantyczna. Klasyczny TF-IDF z regresją logistyczną zatrzymuje się na F1 równym 0,68, podobieństwo semantyczne na embeddingach BGE-M3 daje 0,73, a pełny linear probe na embeddingach dochodzi do 0,75. Tymczasem budżetowy LLM — DeepSeek V4.1 Flash — osiąga F1 = 0,92 i Cohen's kappa 0,86, a na wszystkich 7 strategiach średnie Macro-F1 aż 0,77.

Co więcej, DeepSeek jako jedyny spośród budżetowych modeli poprawnie rozróżnia atak na rząd od ataku na PiS jako partię — 78,1% ścisłej trafności wobec 23–30% u konkurencji. A koszt? Około 46 centów za 10 tysięcy segmentów, więc cały pełny spis ponad 114 tysięcy akapitów zamknął się w niespełna pięciu dolarach.

---

## Slajd 5: RQ1 cz. 2 — Ukryta pułapka: bias partyjny metod
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:55` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż zielony pas na środku (0 p.p.), potem niebieskie kropki (PiS) na prawo i pomarańczowe (Opozycja) na lewo.*

Ale samo F1 nie mówi całej prawdy. W RQ1 zapytaliśmy też: czy błędy metod rozkładają się równo między partiami? Odpowiedź na tym wykresie to jeden z najważniejszych wniosków naszego projektu.

Spójrzcie na górną część wykresu — niebieskie kropki to rządzący PiS, pomarańczowe to opozycja. Proste metody — TF-IDF, podobieństwo semantyczne i few-shot SetFit — masowo zawyżają ataki PiS o 9 do ponad 21 punktów procentowych! Dlaczego? Bo mylą emocjonalną obronę własnych reform z atakiem na przeciwnika. To sztucznie spłaszcza różnicę między rządem a opozycją.

Na dole widzimy dokładnie odwrotną patologię: GPT-4o-mini i Gemini 2.5 Flash-Lite są zbyt zachowawcze. Mają 94% precyzji, ale gubią ironię i pytania retoryczne opozycji — zaniżając jej ataki aż o 12 do 14 punktów procentowych. Dopiero DeepSeek V4.1 Flash trafia dokładnie w zieloną strefę neutralną dla obu stron, bez istotnej nierówności błędów między partiami.

---

## Slajd 6: RQ2 / H1 — Główny zwrot akcji: H1 upada!
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:55` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Zrób krótką pauzę na tym ciemnym slajdzie — pozwól liczbom 43,3% vs 47,7% wybrzmieć.*

Skoro mamy zweryfikowane, bezstronne narzędzie, sprawdźmy naszą główną hipotezę politologiczną H1. Zgodnie z klasyczną teorią spodziewaliśmy się, że gospodarka — bliska portfelom wyborców — będzie bardziej atakująca niż polityka zagraniczna, tradycyjnie traktowana jako ponadpartyjna racja stanu.

Dane z pełnego spisu 114 960 segmentów pokazują coś dokładnie odwrotnego! W gospodarce atak występuje w 44,1% akapitów, a w polityce zagranicznej aż w 48,5% — czyli o 4,5 punktu procentowego więcej.

Sprawdziliśmy, czy to nie przypadek albo błąd agregacji — widzicie cztery testy odporności poniżej. Po dodaniu obronności różnica nadal wynosi −2,9 p.p. Gdy odfiltrujemy wyłącznie akapity potwierdzone tematycznie na poziomie pojedynczego segmentu, przepaść rośnie do −6,6 p.p. Na poziomie całych wypowiedzi to już −2,0 p.p., a w regresji logistycznej z kontrolą partii, roku, izby i błędami klastrowanymi iloraz szans gospodarki wynosi 0,66 (p poniżej 10 do minus 6). H1 zostaje jednoznacznie sfalsyfikowana.

---

## Slajd 7: Dynamika 2015–2022 — Historia Polski na jednym wykresie
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:50` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie głosu. Wskaż szczyt w 2021 r. (61%) oraz skrzyżowanie linii w 2022 r.*

Dlaczego polska polityka zagraniczna wygrywa z gospodarką? Ten wykres tłumaczy wszystko w trzy sekundy.

Przez niemal całą badaną dekadę, od 2016 do 2021 roku, polityka zagraniczna w polskim Sejmie nie była spokojną dyplomacją — była najostrzejszą osią polaryzacji: spór o artykuł 7, TSUE, KPO i suwerenność. W 2021 roku, gdy nałożyły się spór o KPO i kryzys na granicy z Białorusią, odsetek ataków w polityce zagranicznej wystrzelił powyżej 60%, a w migracjach powyżej 50%.

I spójrzcie na rok 2022 — niesamowity naturalny eksperyment! Po agresji Rosji na Ukrainę zadziałał klasyczny efekt jednoczenia się wokół flagi: ataki w polityce zagranicznej spadły z 61,7% do 51,0% (o ponad 10 punktów procentowych). W tym samym momencie inflacja i Polski Ład wywindowały gospodarkę na historyczne maksimum 56,2% — i linie się skrzyżowały.

---

## Slajd 8: RQ2 / H2 — Mapa cieplna: Partia × Temat
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:50` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Pokaż gradient od ciemnej czerwieni na górze (Konfederacja) do jasnego żółtego na dole (PiS).*

Przejdźmy teraz do hipotezy H2 — czy ten wzorzec jest taki sam dla wszystkich partii? Ta mapa cieplna, uporządkowana od najbardziej do najmniej konfrontacyjnej partii, od razu zdradza odpowiedź.

Po pierwsze, ogromna asymetria rząd–opozycja. Rządzący PiS atakuje dwa do trzech razy rzadziej niż kluby opozycyjne — w granicach 18,2% do 34,2%, bo jako obóz władzy dużo częściej prezentuje i broni własnych projektów ustaw.

Na przeciwnym biegunie mamy Konfederację — hiper-konfrontacyjną w każdym pojedynczym temacie, między 67,2% a 79,2%! Wyraźnie widać też, że w migracjach najniższy poziom ataków notują KP-PSL i Kukiz'15, podczas gdy w obronności ostro rosną ataki KO i PSL. Test ilorazu wiarygodności potwierdza interakcję partia razy temat z p poniżej 10 do minus 36.

---

## Slajd 9: RQ2 / H2 cz. 2 — Efekt tematu per partia
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:40` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż długie turkusowe paski KP-PSL i PiS w lewo oraz samotny czerwony pasek Lewicy w prawo.*

Jeśli wyizolujemy wyłącznie różnicę między gospodarką a polityką zagraniczną dla każdej partii osobno, zobaczymy, kto tak naprawdę napędza odwrócenie H1.

Głównym motorem są dwa kluby: KP-PSL (różnica −12,7 p.p.) oraz rządzący PiS (−10,9 p.p.)! W gospodarce PiS niemal nie atakuje — zaledwie 23,3% — ale gdy temat schodzi na politykę zagraniczną, przechodzi do kontrofensywy i skacze do 34,2%.

Zupełnie inaczej zachowuje się Lewica: to jedyna większa partia w Polsce, u której profil jest zgodny z pierwotną H1 — częściej atakuje w gospodarce (63,0%) niż w polityce zagranicznej (58,9%).

---

## Slajd 10: Pytanie pomocnicze — Wszystkie 7 strategii komunikacyjnych
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie głosu. Wskaż pierwszą kolumnę (Atak maleje w dół) i drugą kolumnę (Legitymizacja rośnie w dół).*

W projekcie zadaliśmy też pytanie pomocnicze: skoro w części tematów ataków jest mniej, to co politycy robią w zamian? Na tej macierzy tematy ułożyliśmy od najbardziej do najmniej atakujących.

Spójrzcie na pierwsze dwie kolumny — widać wyraźną substytucję. Im rzadziej pada atak, tym częściej rośnie legitymizacja działań: od około 32,8% w gospodarce aż po ponad 42,5% w migracjach i 43,4% w bezdomności.

Co więcej, ta tabela tłumaczy charakter obu głównych pól debaty: gospodarka ma wysoki udział odwołania do autorytetu i twardych danych (28,5%), podczas gdy polityka zagraniczna bije rekord w polaryzującym podziale My kontra oni (21,9%) oraz emocjach (29,4%).

---

## Slajd 11: Studium przypadku: Bezdomność (N = 445)
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż wielką liczbę 74% po prawej i kontrast czerwonego paska (Bezdomność) z turkusowym (Polityka zagraniczna).*

Szczególnie ciekawie wypada nasze studium przypadku: bezdomność. Ponieważ klasyfikator CAP nie ma osobnej kategorii dla bezdomności, wyodrębniliśmy wszystkie 445 segmentów w całym korpusie słowami kluczowymi.

Pierwsze zaskoczenie: aż 74% parlamentarnych wypowiedzi o bezdomności w ogóle NIE wpada do kategorii Mieszkalnictwo — kryje się w pomocy społecznej i prawie! Gdybyśmy nie zrobili ekstrakcji słownikowej, stracilibyśmy trzy czwarte materiału.

Drugie zaskoczenie: bezdomność to najbardziej niepartyjny, humanitarno-ekspercki temat w polskim Sejmie. Atak pada tu tylko w 24,7% segmentów — prawie dwa razy rzadziej niż w polityce zagranicznej. W zamian politycy masowo używają legitymizacji (43,4%), odwołania do autorytetu (28,8%) i współczucia.

---

## Slajd 12: RQ3 — Grafy „kto kogo atakuje” (Gospodarka vs Polityka zagr.)
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:55` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie głosu. Porównaj palcem środek lewego grafu (pusty) ze środkiem prawego (wielki niebieski węzeł UE / Zagranica!).*

Przechodzimy do RQ3 — kto kogo atakuje? Na ekranie macie dwie skierowane sieci: po lewej gospodarka, po prawej polityka zagraniczna. Grubość strzałek pokazuje odsetek ataków danej partii skierowany w konkretny cel, a nazwiska polityków zmapowaliśmy automatycznie na partie z metadanych ParlaMint.

Po lewej, w gospodarce, mamy klasyczną wojnę domową: wszystkie partie opozycji — KO, Lewica, KP-PSL, Konfederacja, Kukiz'15 — strzelają niemal wyłącznie w Rząd i PiS (od 75 do ponad 90% ataków). PiS odpowiada ogniem w opozycję ogólnie i poprzednie rządy.

A teraz spójrzcie w prawo, na politykę zagraniczną — w samym środku wyrasta potężny nowy cel: Unia Europejska i zagranica! Dla PiS to aż 36% wszystkich ataków w polityce zagranicznej, a dla Konfederacji 24%. Opozycja nadal bije przede wszystkim w rząd — czyli obie strony toczą w tym samym temacie dwie zupełnie różne wojny.

---

## Slajd 13: RQ3 / H3 — Cele ataków we wszystkich tematach i Top 6
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż jasnoniebieskie pasy UE/Zagranica w Migracjach i Polityce zagranicznej oraz tabelę Top 6 po prawej.*

Ta zmiana struktury celów potwierdza hipotezę H3 z potężną siłą: chi-kwadrat przekracza 7 121, a Cramér's V między gospodarką a polityką zagraniczną wynosi 0,335. Udział celu UE i zagranica rośnie niemal dziesięciokrotnie — z 1,3% w gospodarce do 17,1% w polityce zagranicznej i 18,1% w migracjach.

Po prawej mamy ranking najczęściej imiennie atakowanych podmiotów w całym korpusie: liderują premier Mateusz Morawiecki (ponad 1 170 wzmianek), PiS jako partia (ponad 1 080), PO/KO oraz Antoni Macierewicz, który w debatach o obronności był głównym celem opozycji. Poniżej autentyczny cytat z Sejmu ilustrujący nasz węzeł UE/Zagranica.

---

## Slajd 14: Fightin' Words — Słownik ataku każdej partii
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie głosu. Wskaż po jednym charakterystycznym słowie z 3–4 paneli.*

Żeby zajrzeć jeszcze głębiej w treść samych ataków, użyliśmy kanonicznego algorytmu Fightin' Words Monroe, Colaresiego i Quinna — ważonego log-odds z priorem Dirichleta — wyłącznie na segmentach z atakiem.

Wynik jest jak rentgen polskiej polityki, bez pudła rozpoznalibyśmy każdą partię nawet bez podpisu: PiS atakuje przeszłość i rywala (platformy, obywatelskiej, psl), KO uderza w rząd i finanse (pis, finansów, pieniędzy), KP-PSL ma na szczycie rolników i Macierewicza (rolników, macierewicz, rolnikom), Lewica usługi publiczne i pandemię (covid, zdrowia, pandemii), a Konfederacja i Kukiz'15 mówią językiem antyfiskalnym i antysystemowym (podatki, imigrantów, ludzie oraz vat, podatków, wolną).

---

## Slajd 15: H5 — Czy wybór metody zmienia końcowy wniosek?
**Mówi:** `ALEKSANDER` &nbsp;|&nbsp; **Czas:** `0:50` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Przejęcie / kontynuacja. Wskaż, że wszystkie 6 punktów leży na lewo od przerywanej linii zera, i wskaż pomarańczowy punkt M2.*

Na koniec wracamy do metodologii i hipotezy H5: czy nasz główny wniosek o odwróceniu H1 zależy od wybranej metody detekcji? Oceniliśmy dokładnie te same 29 646 segmentów wszystkimi sześcioma metodami — w tym dwoma zupełnie niezależnymi modelami LLM: DeepSeek V4.1 oraz Qwen 3.7 Flash.

Werdykt jest niezwykle mocny. Po pierwsze, wszystkie sześć metod — nawet najprostszy TF-IDF — zgodnie lądują na lewo od zera i odrzucają H1 przy p poniżej 0,004! A oba niezależne LLM-y zgadzają się ze sobą na prawie 30 tysiącach segmentów w 89,2% przypadków (kappa 0,78).

Po drugie jednak, wybór metody drastycznie zmienia szacowaną skalę efektu: naiwne podobieństwo semantyczne M2 przeszacowuje różnicę niemal trzykrotnie (−11,4 p.p. wobec −4,4 p.p.). Wniosek dla praktyków NLP jest jasny: do jakościowego kierunku czasem wystarczy TF-IDF, ale do rzetelnej skali i porównań między partiami budżetowy LLM jest dziś bezkonkurencyjny.

---

## Slajd 16: Podsumowanie 4 hipotez i zakończenie
**Mówi:** `KAMIL` &nbsp;|&nbsp; **Czas:** `0:45` &nbsp;|&nbsp; **Wskazówka sceniczna:** *Wskaż po kolei 4 karty na ciemnym tle i podaj adres repozytorium GitHub.*

Podsumowując nasz projekt w czterech zdaniach. H1 — obalona w bardzo ciekawy sposób: w Polsce 2015–2022 polityka zagraniczna nie była ponadpartyjna, lecz bardziej atakująca niż gospodarka, aż do zwrotu wojenno-inflacyjnego w 2022 roku. H2 — potwierdzona z ogromną siłą: opozycja atakuje 2–3 razy częściej niż rząd, a PiS i PSL najbardziej eskalują w sprawach zagranicznych.

H3 — potwierdzona: tematyka diametralnie zmienia cel ataku, otwierając front na UE w sprawach zagranicznych i migracyjnych. H5 — kierunek jest w 100% stabilny między metodami, ale skala i brak biasu partyjnego wymagają współczesnego LLM-a. Cały kod, 100-procentowy spis 114 960 oznakowanych segmentów, Złoty Standard 600 akapitów i wytyczne anotacji są już opublikowane w otwartym repozytorium na GitHubie. Dziękujemy za uwagę — chętnie odpowiemy na pytania!

---

# Q&A — Najtrudniejsze pytania z sali i gotowe odpowiedzi

### 1. Dlaczego Złoty Standard zbudowaliście modelami flagowymi, a nie ręcznie? Czy to nie jest ocenianie LLM-a przez LLM-a?
Świadomie rozdzieliliśmy rodziny i klasy modeli: Złoty Standard (N=600) to konsensus trzech niezależnych modeli flagowych (Claude Sonnet 5.5, GPT-4.1 i Gemini 3.8 Flash — 84,8% jednomyślności 3/3, Fleiss κ = 0,80) z arbitrażem Claude Opus 5.5 na wszystkich 95 sporach. Natomiast w RQ1 oceniamy budżetowe modele z innych rodzin (DeepSeek, Qwen, Gemini-2.5, GPT-4o-mini). Co ważne, w repozytorium dołączyliśmy gotowy plik CSV, codebook i lokalny web-anotator (`annotator.html`) — po dodaniu ręcznej anotacji ludzkiej cały benchmark przelicza się jedną komendą.

### 2. Dlaczego H1 wyszła odwrotnie niż przewidywaliście w koncepcji? Czy to nie błąd klasyfikatora CAP?
Wykluczyliśmy błąd klasyfikatora czterema niezależnymi kontrolami: (1) efekt utrzymał się po dodaniu obronności (−2,9 p.p.), (2) wzrósł jeszcze mocniej po odfiltrowaniu akapitów potwierdzonych tematycznie na poziomie segmentu (−6,6 p.p.), (3) potwierdził się na poziomie całych wypowiedzi (−2,0 p.p.) i (4) wystąpił we wszystkich 6 metodach detekcji, włącznie z czystym TF-IDF. Politologicznie to bardzo spójny wynik: w latach 2016–2021 polska polityka zagraniczna została silnie upartyjniona sporem z UE (szczyt 61% w 2021), a gospodarka zawiera dużo technicznych debat budżetowych.

### 3. Czy fakt, że PiS miał 2× mniej ataków niż opozycja, nie wynika z uprzedzenia modelu DeepSeek przeciwko opozycji?
Sprawdziliśmy to bezpośrednio w audycie biasu na Złotym Standardzie (slajd 5): DeepSeek V4.1 Flash ma zerowe obciążenie dla PiS i niemal zerowe dla opozycji, a test chi-kwadrat jednorodności błędów między partiami jest nieistotny (p = 0,56). Asymetria rząd–opozycja jest dobrze znanym zjawiskiem w literaturze (tzw. incumbency effect): obóz rządzący poświęca znaczną część czasu mównicy na prezentację i legitymizację własnych ustaw, podczas gdy rolą opozycji jest ich krytyka i rozliczanie.

### 4. Dlaczego pominęliście RQ4 (programy wyborcze i teorię issue ownership)?
Świadomie zawęziliśmy zakres do pełnej głębokości dyskursu parlamentarnego, co pozwoliło nam zamiast próbki objąć 100% pełny spis ponad 114 tys. segmentów z lat 2015–2022, przetestować 8 wariantów metod i przeprowadzić krzyżową walidację dwoma niezależnymi LLM-ami. Pipeline jest modułowy — dodanie korpusu Manifesto Project i policzenie korelacji s_{p,t} to gotowy kolejny krok.

### 5. Jak poradziliście sobie z długimi przemówieniami mieszającymi tematy i z marszałkiem prowadzącym obrady?
Wszystkie wypowiedzi oznaczone jako `#chair` (Przewodniczący — 105 883 wypowiedzi) zostały odfiltrowane już na etapie parsowania XML TEI. Analizę prowadziliśmy na poziomie akapitu (`<seg>`, min. 15 słów), a dodatkowo LLM weryfikował temat CAP każdego pojedynczego segmentu — potwierdzając, że główny wynik H1 jest jeszcze silniejszy na akapitach czystych tematycznie.

### 6. Czemu rzadkie strategie (odwracanie odpowiedzialności, unikanie odpowiedzi) mają niższe kappa?
To klasyczny paradoks częstości (prevalence paradox): obie strategie występują w zaledwie 1,5–4% pojedynczych akapitów (zwłaszcza unikanie odpowiedzi trudno ocenić bez pełnego tekstu poprzedniego pytania z debaty). Dlatego wszystkie hipotezy główne (H1–H3, H5) opieramy na stabilnej kategorii Atak na przeciwnika (Fleiss κ = 0,80 w Gold Standardzie, F1 = 0,92 dla DeepSeek).

### 7. Jak zaimplementowaliście SetFit (M3) bez lokalnego GPU?
Wszystkie embeddingi wygenerowaliśmy zewnętrznym wielojęzycznym modelem `baai/bge-m3` przez OpenRouter API. Na tych zamrożonych wektorach zbudowaliśmy kontrastywny klasyfikator few-shot (k=32 przykłady na klasę z cechami odległości od centroidów pozytywnych/negatywnych + głowica logistyczna) oraz dla uczciwego porównania pełny 5-fold linear probe (M3+).

### 8. Ile dokładnie kosztował cały projekt — czy badacz może to powtórzyć za małe pieniądze?
Całość — łącznie z budową Złotego Standardu na 4 modelach flagowych (Sonnet 5.5, GPT-4.1, Gemini 3.8, Opus 5.5), benchmarkiem 4 tanich LLM-ów, embeddingami BGE-M3, pełnym spisem ponad 114 tys. segmentów w DeepSeek V4.1 oraz kontrolnym przebiegiem 30 tys. w Qwen 3.7 — zmieściła się w budżecie poniżej 10 dolarów (~38 zł). Samo powtórzenie pełnego spisu 114 tys. segmentów zwycięskim modelem to dziś koszt poniżej 5 dolarów.
