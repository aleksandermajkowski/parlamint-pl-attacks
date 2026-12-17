#!/usr/bin/env python3
"""
Step 10 (v2 — Natural Human Pogadanka Script):
Generates a 100% natural, conversational Polish presentation script + human Q&A sheet
ready to read aloud directly (MD + clean A4 PDF).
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
        "Uśmiech, luźny start, bez sztywnego wstępu.",
        [
            "Cześć, dzień dobry. Więc tak — zrobiliśmy z Kamilem projekt o tym, yyy, kto kogo atakuje w polskim Sejmie. Bo chyba każdy jak sobie czasem puści jakieś wyrywki z obrad, to ma wrażenie, że tam się w ogóle nie dyskutuje o ustawach, tylko wszyscy na siebie naskakują. No i chcieliśmy sprawdzić na twardych danych, jak to faktycznie wygląda — kto ciśnie najczęściej, o co się najbardziej kłócą i w kogo dokładnie celują.",
        ],
    ),
    (
        2,
        "Pytania badawcze (RQ1–RQ3)",
        "0:45",
        "Wskaż po kolei trzy kolumny: RQ1, RQ2, RQ3.",
        [
            "A więc podzieliliśmy to sobie na trzy rzeczy. Od razu powiem, że odpuściliśmy te programy wyborcze z pierwotnego opisu, żeby się nie rozdrabniać i zrobić sam parlament porządnie.",
            "Pierwsze pytanie jest takie bardziej techniczne — chcieliśmy sprawdzić, jakie modele NLP w ogóle dają radę w polskim języku politycznym. Czyli porównaliśmy stare, proste metody z nowymi tanimi modelami językowymi i sprawdziliśmy nie tylko czy są dokładne, ale też czy przypadkiem nie mają jakiegoś dziwnego skrzywienia na korzyść jednej ze stron.",
            "Drugie pytanie — takie główne o politykę: czy posłowie częściej się gryzą przy gospodarce, czy przy polityce zagranicznej? Nasz pierwszy strzał był taki, że na pewno w gospodarce, bo wiesz — podatki, ceny, portfele ludzi. A zagranica to niby poważne tematy, racja stanu i tak dalej. Zaraz zobaczycie, jak bardzo się pomyliliśmy.",
            "No i trzecie — kto właściwie po kim jedzie, jak te cele ataku się zmieniają w zależności od tematu i jakich słów każda partia używa, jak już kogoś obsmarowuje.",
        ],
    ),
    (
        3,
        "Dane, 7 strategii i zestaw testowy (N = 600)",
        "0:55",
        "Przejedź wzrokiem po lejku u góry, na końcu wskaż zielony pasek na dole.",
        [
            "Dobra, skąd wzięliśmy dane. Użyliśmy bazy ParlaMint — to jest po prostu gotowy, otwarty zbiór transkrypcji z polskiego Sejmu i Senatu z lat 2015–2022. Jest tam ponad dwieście dwadzieścia tysięcy wystąpień.",
            "Pierwsze co zrobiliśmy, to wywaliliśmy wszystkich marszałków, bo ich gadanie w stylu „proszę o spokój” albo „czas minął” nic nam nie daje. I pocięliśmy długie przemówienia na pojedyncze akapity, żeby jeden fragment był o jednym temacie — bo jak poseł wyjdzie na mównicę, to potrafi zacząć od budżetu, a skończyć na czymkolwiek.",
            "Z sześciu głównych partii i sześciu tematów wyszło nam prawie sto piętnaście tysięcy takich akapitów. I zamiast brać z tego jakiś mały wycinek, po prostu przepuściliśmy przez model absolutnie wszystkie. Plus osobno wyciągnęliśmy po słowach kluczowych czterysta czterdzieści pięć fragmentów o bezdomności, żeby mieć taki dodatkowy temat do porównania.",
            "W każdym akapicie szukamy siedmiu strategii — głównie czy jest tam atak na kogoś, ale też emocje, powoływanie się na ekspertów, dzielenie na „my kontra oni”, zrzucanie winy, unikanie odpowiedzi i takie chwalenie własnych ustaw.",
            "No i żeby w ogóle móc uczciwie ocenić, które metody działają dobrze, zrobiliśmy sobie zestaw testowy na sześciuset losowych akapitach. Oceniliśmy je trzema mocnymi modelami z różnych firm — Claude’em, GPT i Gemini. W prawie osiemdziesięciu pięciu procentach cała trójka była w stu procentach zgodna, a te dziewięćdziesiąt pięć przypadków, gdzie się kłócili, rozstrzygnął jeszcze osobno najmocniejszy Claude Opus.",
        ],
    ),
    (
        4,
        "RQ1: Która metoda wygrała i ile to kosztuje",
        "0:45",
        "Pokaż szare paski u góry, potem czerwony pasek DeepSeeka.",
        [
            "No dobra, to jak te wszystkie metody wypadły? Tu na górze, na szaro, macie klasykę — zwykłe liczenie słów TF-IDF, potem embeddingi i SetFit. I jak widać, one dochodzą gdzieś do zero siedemdziesiąt pięć F1. Niby coś łapią, ale w Sejmie politycy ciągle rzucają ironią albo pytaniami z podtekstem i proste metody kompletnie na tym wykładają się na twarz.",
            "A na dole macie tanie modele językowe. Wygrał DeepSeek — ten czerwony pasek — z F1 równym zero dziewięćdziesiąt dwa. I co fajne, to jest jedyny z tych tanich modeli, który naprawdę dobrze ogarnia, czy ktoś atakuje rząd jako taki, czy konkretnie PiS jako partię — prawie osiemdziesiąt procent trafności, gdzie reszta miała po dwadzieścia, trzydzieści.",
            "No i koszt — to jest w ogóle śmieszna kwota. Jakieś czterdzieści sześć centów za dziesięć tysięcy akapitów. Przepuszczenie wszystkich stu piętnastu tysięcy fragmentów wyszło nas niecałe pięć dolarów, czyli jakieś dwie dyszki.",
        ],
    ),
    (
        5,
        "RQ1: Ukryte skrzywienie modeli (bias partyjny)",
        "0:50",
        "Wskaż zielony pas na środku, niebieskie kropki (PiS) po prawej i pomarańczowe (Opozycja) po lewej.",
        [
            "Ale samo F1 to jest połowa historii, bo chcieliśmy zobaczyć, czy te modele mylą się sprawiedliwie, czy może któryś jest, yyy, lekko stronniczy.",
            "I spójrzcie na ten wykres, bo to wyszło mega ciekawie. Niebieska kropka to rządzący PiS, pomarańczowa to opozycja. Ten zielony pas po środku to idealne zero, czyli brak skrzywienia.",
            "U góry wszystkie proste metody — embeddingi, SetFit, TF-IDF — wywalają niebieską kropkę mocno w prawo. Czyli strasznie zawyżają ataki PiS-u, nawet o ponad dwadzieścia punktów procentowych. No bo jak minister z mównicy głośno i emocjonalnie broni własnej ustawy, to prosty klasyfikator myśli sobie: „o, podniesiony ton, na pewno atak!”. A tam nie ma żadnego ataku.",
            "Na dole mamy dokładnie odwrotny problem: GPT-4o-mini i Gemini są takie aż za grzeczne. Jak ktoś z opozycji rzuci jakąś złośliwą ironią, to one tego często nie łapią i zaniżają ataki opozycji o jakieś czternaście punktów.",
            "A w samym środku siedzi DeepSeek — obie kropki praktycznie na zerze, w zielonym polu. Dlatego bez kombinowania użyliśmy właśnie jego na reszcie danych.",
        ],
    ),
    (
        6,
        "H1: Główna niespodzianka (Gospodarka vs Zagranica)",
        "0:45",
        "Krótka pauza na ciemnym slajdzie, niech zobaczą 44,1% vs 48,6%.",
        [
            "Okej, no to przechodzimy do tej naszej głównej hipotezy — że w gospodarce politycy cisną po sobie bardziej niż w polityce zagranicznej.",
            "I… no wyszło dokładnie odwrotnie. Jak widzicie na górze: w gospodarce atak jest w czterdziestu czterech procentach akapitów, a w polityce zagranicznej w prawie czterdziestu dziewięciu. Cztery i pół punktu więcej na zagranicy.",
            "Na początku myśleliśmy, że może coś nam się rozjechało z etykietami tematów, więc sprawdziliśmy to na cztery różne sposoby — macie to w tym białym boksie na dole. Dorzuciliśmy obronność — dalej to samo. Odfiltrowaliśmy tylko te akapity, gdzie temat był potwierdzony co do pojedynczego paragrafu — różnica wręcz urosła do ponad sześciu i pół punktu. Zlepiliśmy akapity z powrotem w całe przemówienia — dalej więcej na zagranicy. W regresji logistycznej z kontrolą partii i roku też wychodzi to samo. Więc pierwsza hipoteza oficjalnie nie przeszła.",
        ],
    ),
    (
        7,
        "Jak to się zmieniało w latach 2015–2022",
        "0:45",
        "Wskaż szczyt w 2021 r. i skrzyżowanie linii w 2022 r.",
        [
            "No i pewnie pytacie: dobra, ale czemu tak wyszło? Czemu u nas o zagranicy kłócą się bardziej niż o pieniądzach? Ten wykres w sumie załatwia sprawę.",
            "Popatrzcie na lata 2016–2021 — ta niebieska linia, polityka zagraniczna, cały czas wisi nad czerwoną gospodarką. No bo w Polsce w tych latach polityka zagraniczna to w ogóle nie była spokojna dyplomacja, tylko non stop awantura z Brukselą: praworządność, TSUE, KPO, suwerenność. W 2021 roku, jak do tego doszedł jeszcze kryzys na granicy z Białorusią, to zagranica wystrzeliła ponad sześćdziesiąt jeden procent, a migracje — ta przerywana linia — też poleciały w górę.",
            "I spójrzcie na sam prawy brzeg, rok 2022. Wybucha wojna w Ukrainie i nagle przy polityce zagranicznej wszyscy trochę spuszczają z tonu — spadek o ponad dziesięć punktów. A w tym samym czasie wchodzi inflacja i Polski Ład, więc czerwona gospodarka leci na pięćdziesiąt sześć procent i dopiero wtedy te dwie linie się zamieniają miejscami.",
        ],
    ),
    (
        8,
        "Mapa cieplna: Partia × Temat",
        "0:45",
        "Pokaż ciemną czerwień na górze (Konfederacja) i żółty pas na dole (PiS).",
        [
            "Dobra, to teraz zobaczmy, jak to wygląda z podziałem na partie. Tutaj ułożyliśmy je od najbardziej bojowej na samej górze do najspokojniejszej na dole.",
            "Od razu widać dwie rzeczy. Na dole jest PiS — cały żółty, od osiemnastu do trzydziestu czterech procent. Czyli rząd atakuje dwa, trzy razy rzadziej niż opozycja. Co w sumie ma sens, bo jak rządzisz, to większość czasu na mównicy tłumaczysz własne ustawy i się chwalisz, a od krytykowania jest opozycja.",
            "Na samej górze jest Konfederacja — cała na ciemnoczerwono, od prawie siedemdziesięciu do prawie osiemdziesięciu procent ataku w każdym jednym temacie. Widać też fajne różnice w konkretnych polach, na przykład w obronności mocno grzeją KO i PSL, a w migracjach PSL i Kukiz właściwie odpuszczają. Więc druga hipoteza — że partia i temat mocno ze sobą grają — zdecydowanie się potwierdza.",
        ],
    ),
    (
        9,
        "Różnica Gospodarka vs Zagranica dla każdej partii",
        "0:35",
        "Wskaż długie paski PSL i PiS w lewo oraz czerwony pasek Lewicy w prawo.",
        [
            "A tutaj macie to rozbite jeszcze prościej — każdy pasek to różnica między gospodarką a polityką zagraniczną dla jednej partii. Jak pasek idzie w lewo, to partia bardziej ciśnie na zagranicy.",
            "No i widać od razu, kto najbardziej napędza ten wynik: PSL i rządzący PiS. PiS w gospodarce prawie nikogo nie atakuje — dwadzieścia trzy procent — ale jak tylko temat schodzi na politykę zagraniczną, to skaczą o jedenaście punktów w górę.",
            "Jedyna duża partia, która zachowuje się tak, jak na początku obstawialiśmy, to Lewica na samym dole — oni faktycznie mocniej cisną w gospodarce niż w zagranicy, sześćdziesiąt trzy do pięćdziesięciu dziewięciu procent.",
        ],
    ),
    (
        10,
        "Wszystkie 7 strategii — co robią zamiast atakować?",
        "0:40",
        "Pokaż pierwszą kolumnę (maleje w dół) i drugą (rośnie w dół).",
        [
            "Sprawdziliśmy też przy okazji taką poboczną rzecz: dobra, a jak w jakimś temacie mniej się wyzywają, to co robią zamiast tego?",
            "Ułożyliśmy tematy od góry do dołu, więc w pierwszej kolumnie ataki lecą w dół — od prawie pięćdziesięciu procent w zagranicznej do dwudziestu pięciu w bezdomności. I teraz spójrzcie na drugą kolumnę obok, czyli legitymizację działań — idzie dokładnie na odwrót! Im mniej ataku, tym więcej tłumaczenia, że nasze propozycje są dobre i potrzebne. W migracjach i bezdomności to już ponad czterdzieści dwa procent.",
            "Fajnie też widać różnicę między gospodarką a zagranicą: w gospodarce częściej rzucają danymi i autorytetami — trzecia kolumna, prawie dwadzieścia dziewięć procent. A w zagranicznej lecą rekordowe emocje i dzielenie na „my kontra oni”.",
        ],
    ),
    (
        11,
        "Bezdomność jako osobny przypadek (N = 445)",
        "0:40",
        "Wskaż wielkie 74% po prawej i czerwony słupek po lewej.",
        [
            "I dwa słowa o tej bezdomności, bo wyszły tu dwie mega ciekawe rzeczy.",
            "Pierwsza — ta wielka liczba siedemdziesiąt cztery procent po prawej. Tyle wypowiedzi o bezdomności w ogóle nie wpada do kategorii „Mieszkalnictwo” w standardowym podziale tematów. One siedzą w pomocy społecznej albo w prawie. Więc jakbyśmy nie wyciągnęli ich osobno po słowach kluczowych, to trzy czwarte tematu by nam po prostu zniknęło.",
            "A druga rzecz — zobaczcie po lewej, bezdomność to jest zdecydowanie najbardziej ludzki i najmniej kłótliwy temat w Sejmie. Atak jest tu dwa razy rzadszy niż w polityce zagranicznej — niecałe dwadzieścia pięć procent. Zamiast na siebie naskakiwać, posłowie częściej sięgają po autorytety, empatię i tłumaczą rozwiązania. Chociaż wiadomo — tu w czarnym okienku macie przykład, że nawet przy bezdomności czasem ktoś komuś potrafi wbić szpilę.",
        ],
    ),
    (
        12,
        "RQ3: Sieci „kto kogo atakuje”",
        "0:50",
        "Pokaż lewy wykres (wszyscy w rząd), potem niebieski klocek UE/Zagranica po prawej.",
        [
            "No i teraz chyba najfajniejszy wykres w całej prezentacji — kto dokładnie w kogo strzela. Po lewej gospodarka, po prawej polityka zagraniczna. Każda strzałka pokazuje, jaki procent ataków danej partii idzie w dany cel. Jak ktoś wymieniał konkretnego posła z nazwiska, to automatycznie mapowaliśmy go na jego partię.",
            "Na lewo, w gospodarce, sprawa jest banalna. Wszystkie partie opozycyjne — KO, PSL, Kukiz, Lewica, Konfederacja — biją właściwie w jeden punkt: w rząd i PiS. Od siedemdziesięciu pięciu do nawet dziewięćdziesięciu pięciu procent ich ataków. A PiS oddaje w opozycję ogólnie, w poprzednie rządy i trochę bezpośrednio w KO.",
            "A teraz popatrzcie na prawo, polityka zagraniczna. Nagle w środku pojawia się duży niebieski kafelek — Unia Europejska i zagranica. I u PiS-u ponad jedna trzecia wszystkich ataków idzie właśnie tam — trzydzieści sześć procent. U Konfederacji dwadzieścia cztery procent, nawet u Lewicy łapie się jedenaście. Ale KO, PSL czy Kukiz dalej strzelają prawie wyłącznie w rząd. Czyli gadają o tym samym temacie, ale celują w zupełnie różne rzeczy.",
        ],
    ),
    (
        13,
        "Cele ataków we wszystkich tematach i Top 6",
        "0:40",
        "Wskaż jasnoniebieski pasek UE w Migracjach i PZ, potem ranking Top 6 po prawej.",
        [
            "Tu po lewej macie to samo zebrane dla wszystkich sześciu tematów. Ten jasnoniebieski pasek Unii i zagranicy w gospodarce prawie nie istnieje — nieco ponad jeden procent. A w polityce zagranicznej i w migracjach puchnie kilkunastokrotnie, do siedemnastu–osiemnastu procent. Czyli trzecia hipoteza — że temat zmienia cel ataku — zdecydowanie się potwierdza.",
            "A po prawej wrzuciliśmy taką ciekawostkę: kto najczęściej dostawał z imienia i nazwiska w całym tym okresie. Na pierwszym miejscu premier Morawiecki, prawie tysiąc dwieście razy. Zaraz za nim PiS jako partia, potem PO, no i na czwartym miejscu Antoni Macierewicz, który w debatach o obronności zbierał potężny ogień od opozycji.",
        ],
    ),
    (
        14,
        "Fightin' Words — słownik ataku każdej partii",
        "0:40",
        "Przeleć wzrokiem po 6 małych wykresach i rzuć po 2–3 słowa na partię.",
        [
            "Chcieliśmy też zobaczyć nie tylko kto w kogo celuje, ale jakim językiem. Użyliśmy takiego algorytmu Fightin' Words — on po prostu bierze same ataki i wyciąga słowa, których dana partia używa dużo częściej niż wszystkie inne.",
            "I serio, gdyby tu zasłonić nazwy partii, to chyba każdy i tak by zgadł, kto jest kim: u PiS-u „Platformy”, „obywatelskiej”, „PSL”, „europejskiej” i „rządów” — czyli granie na poprzednikach i Unii. U KO — „PiS”, „finansów”, „pieniędzy”, „SKOK”, „podatek”. U Lewicy — „covid”, „zdrowia”, „pandemii”, „Polek”, „pracownicy”. U PSL-u — „rolników” i oczywiście „Macierewicz”. U Konfederacji — „podatki”, „imigrantów”, „socjalizm”. A u Kukiza — „VAT”, „podatków”, „urzędy”, „spółdzielni”.",
            "To też fajnie potwierdza, że model nie wyłapał jakiegoś losowego szumu, tylko autentyczny język każdej z tych partii.",
        ],
    ),
    (
        15,
        "H5: Czy wybór metody zmienia wynik?",
        "0:45",
        "Pokaż, że wszystkie 6 kropek jest na lewo od zera, a potem pomarańczowy pasek M2.",
        [
            "I na sam koniec wróciliśmy jeszcze do tej metodologii z początku: okej, obaliliśmy pierwszą hipotezę, ale czy to nie jest przypadkiem tak, że wyszło nam tak tylko dlatego, że użyliśmy DeepSeeka?",
            "Żeby to sprawdzić, przepuściliśmy dokładnie te same trzydzieści tysięcy akapitów przez sześć różnych metod — w tym przez drugi, zupełnie inny model językowy, Qwena, który zgodził się z DeepSeekiem w prawie dziewięćdziesięciu procentach.",
            "I spójrzcie na wykres — wszystkie sześć kropek jest na lewo od tej przerywanej kreski zera. Nawet ten najstarszy, najprostszy TF-IDF mówi dokładnie to samo: w zagranicznej jest więcej ataków niż w gospodarce. Czyli sam kierunek wniosku jest pewny niezależnie od narzędzia.",
            "Ale jest haczyk — zobaczcie na ten pomarańczowy pasek M2, podobieństwo semantyczne. On rozciąga różnicę prawie trzy razy za mocno, do minus jedenastu punktów zamiast czterech i pół. Więc wniosek jest prosty: jak chcesz tylko z grubsza wyczuć kierunek, stare metody czasem wystarczą, ale jak chcesz mieć realne liczby i nie skrzywdzić żadnej partii biasem, to dzisiaj tani LLM wygrywa bez konkurencji.",
        ],
    ),
    (
        16,
        "Podsumowanie i zakończenie",
        "0:40",
        "Wskaż kolejno 4 kafelki i link do GitHuba w prawym dolnym rogu.",
        [
            "No i tyle, na koniec takie krótkie spięcie wszystkiego w całość: pierwsza hipoteza upadła — w latach 2015–2022 to w polityce zagranicznej, a nie w gospodarce, było więcej ataków, dopiero wojna i inflacja w 2022 to odwróciły.",
            "Druga się potwierdziła — opozycja atakuje dwa, trzy razy częściej niż rząd, partie mocno się między sobą różnią, a bezdomność okazała się najspokojniejszym tematem. Trzecia też przeszła — w gospodarce wszyscy kłócą się o rząd w kraju, a w zagranicznej i migracjach wielkim celem staje się Unia Europejska. No i metodologicznie — wszystkie metody dają ten sam kierunek, ale tylko tani LLM nie rozjeżdża skali i nie faworyzuje żadnej ze stron.",
            "Cały kod, wszystkie dane, nasz zestaw testowy i prezentację wrzuciliśmy na publicznego GitHuba, link macie na dole po prawej. Dzięki wielkie za uwagę — jak macie jakieś pytania, to dawajcie!",
        ],
    ),
]

QA = [
    (
        "1. Czemu próba złota jest zrobiona modelami, a nie ręcznie? Czy to nie jest ocenianie LLM-a przez LLM-a?",
        "Specjalnie rozdzieliliśmy firmy i półki cenowe: zestaw testowy 600 przykładów zrobiły trzy topowe modele (Claude Sonnet, GPT-4.1, Gemini — prawie 85% zgody 3 na 3) plus Opus na sporach. A potem ocenialiśmy na tym tanie modele zupełnie innych rodzin (DeepSeek, Qwen, TF-IDF, BGE-M3). Plus w repo wrzuciliśmy gotową stronkę do przeklikania tych 600 przykładów ręcznie i jeden skrypt, który wszystko przelicza na ludzkich etykietach."
    ),
    (
        "2. Czemu H1 wyszła odwrotnie niż zakładaliście? Nie pomylił się klasyfikator tematów?",
        "Sprawdziliśmy to na cztery sposoby: dodaliśmy obronność, odfiltrowaliśmy akapity potwierdzone tematycznie jeden po drugim, zwinęliśmy to do całych przemówień i puściliśmy wszystkie sześć metod (nawet TF-IDF). Za każdym razem wychodzi to samo. A w historii Polski 2016–2021 to ma pełny sens — polityka zagraniczna to była wtedy non stop wojna z UE o praworządność i KPO, a gospodarka to w dużej mierze nudne, techniczne debaty o poprawkach budżetowych."
    ),
    (
        "3. Czemu PiS ma 2–3× mniej ataków — może model jest uprzedzony do opozycji?",
        "Właśnie po to robiliśmy wykres na slajdzie 5! Na zestawie testowym DeepSeek ma praktycznie zerowe skrzywienie dla obu stron (+1,9 p.p. PiS, +1,1 p.p. opozycja, chi-kwadrat p = 0,56). To jest normalny efekt partii rządzącej: ministrowie i posłowie władzy większość czasu na mównicy tłumaczą i bronią swoich ustaw, a opozycja wchodzi głównie po to, żeby je krytykować."
    ),
    (
        "4. Czemu nie zrobiliście RQ4 (programów wyborczych)?",
        "Świadomie to obcięliśmy, żeby zamiast robić połowiczne próbki, przejechać 100% wszystkich akapitów z Sejmu i Senatu (prawie 115 tys.), przetestować 8 wariantów metod i puścić drugi niezależny LLM jako kontrolę. Kod jest modułowy, więc dorzucenie programów z Manifesto Project to gotowy następny etap."
    ),
    (
        "5. Jak sobie poradziliście z długimi przemówieniami i marszałkami?",
        "Marszałków wywaliliśmy już przy parsowaniu XML-a (ponad 105 tys. porządkowych wtrąceń). Długie wystąpienia pocięliśmy na pojedyncze akapity (min. 15 słów), a przy okazji model sam weryfikował temat każdego akapitu osobno."
    ),
    (
        "6. Czemu rzadkie strategie (unikanie, odwracanie) mają słabszą zgodność?",
        "Bo występują w ledwie 1,5–5% pojedynczych akapitów — zwłaszcza unikanie odpowiedzi trudno wyłapać bez tekstu wcześniejszego pytania z sali. Dlatego wszystkie główne hipotezy oparliśmy na bardzo stabilnym ataku na przeciwnika (Fleiss kappa 0,80 w próbie złotej, F1 = 0,92 dla DeepSeeka)."
    ),
    (
        "7. Jak odpaliliście SetFit (M3) bez lokalnej karty graficznej?",
        "Wzięliśmy gotowe wielojęzyczne embeddingi BGE-M3 przez API OpenRoutera i na nich zbudowaliśmy kontrastywny klasyfikator few-shot (po 32 przykłady na klasę z odległościami od centroidów), a do porównania dodatkowo pełny linear probe (M3+)."
    ),
    (
        "8. Ile realnie kosztował cały ten projekt?",
        "Absolutnie wszystko razem — 4 flagowe modele na próbie złotej, benchmark 4 tanich modeli, embeddingi, drugi kontrolny LLM na 30 tys. akapitów i pełny spis 115 tys. segmentów w DeepSeeku — zmieściło się w 9 dolarach z groszami (~35 zł). Samo powtórzenie pełnego spisu zwycięskim modelem to niecałe 5 dolarów."
    ),
]


def main():
    # 1. Write clean Markdown file
    md = [
        "# Skrypt mówiony do prezentacji — *Kto, kogo atakuje? (ParlaMint-PL 5.0)*",
        "",
        "**Styl:** naturalna pogadanka (do czytania 1:1 jak lektor, bez sztywnej gadki)  ",
        "**Łączny czas:** ~10–11 minut + Q&A  ",
        "**Prezentacja:** `presentation/Kto_kogo_atakuje_ParlaMint_PL.pdf` (16 slajdów)",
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

    md.append("# Ściąga na pytania z sali (Q&A)")
    md.append("")
    for q, a in QA:
        md.append(f"### {q}")
        md.append(a)
        md.append("")

    md_path = PRES_DIR / "TEKST_PREZENTACJI.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {md_path}")

    # 2. Render clean, high-readability A4 PDF cue sheet (big comfortable font for reading straight off screen/print!)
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
  body {{ font-family: "IBM Plex Sans", "DejaVu Sans", sans-serif; color: #0F172A; font-size: 11pt; line-height: 1.54; }}
  h1 {{ font-size: 18pt; color: #0F2942; margin: 0 0 4px 0; }}
  .sub {{ font-size: 9.8pt; color: #475569; margin-bottom: 14px; padding-bottom: 8px; border-bottom: 2.5px solid #0F2942; }}
  .card {{ border: 1px solid #CBD5E1; border-left: 4px solid #0F2942; border-radius: 0 8px 8px 0; padding: 10px 14px; margin-bottom: 11px; break-inside: avoid; }}
  .chead {{ display: flex; align-items: center; gap: 8px; margin-bottom: 4px; }}
  .num {{ background: #0F2942; color: #FFF; font-family: "IBM Plex Mono", monospace; font-size: 9pt; font-weight: 700; padding: 2px 8px; border-radius: 4px; }}
  .title {{ font-weight: 700; font-size: 11pt; color: #0F2942; flex: 1; }}
  .dur {{ font-family: "IBM Plex Mono", monospace; font-size: 9pt; color: #64748B; }}
  .cue {{ font-size: 9.2pt; color: #0E7490; font-style: italic; margin-bottom: 7px; }}
  .txt p {{ margin: 0 0 7px 0; }}
  .txt p:last-child {{ margin-bottom: 0; }}
  h2 {{ font-size: 15pt; color: #0F2942; margin-top: 12px; border-bottom: 2px solid #D0342C; padding-bottom: 4px; page-break-before: always; }}
  .qa {{ margin-bottom: 12px; break-inside: avoid; }}
  .q {{ font-weight: 700; color: #0F2942; margin-bottom: 3px; }}
  .a {{ padding-left: 10px; border-left: 3px solid #CBD5E1; color: #1E293B; }}
</style></head><body>
<h1>Skrypt mówiony — Kto, kogo atakuje? (ParlaMint-PL 5.0)</h1>
<div class="sub">Wersja naturalna (do czytania 1:1) &nbsp;·&nbsp; 16 slajdów &nbsp;·&nbsp; ok. 10–11 minut + ściąga Q&amp;A</div>
{''.join(blocks)}
<h2>Ściąga na trudne pytania z sali (Q&amp;A)</h2>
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
