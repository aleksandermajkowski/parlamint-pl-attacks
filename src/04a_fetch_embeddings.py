#!/usr/bin/env python3
"""
Step 4a: Fetch external multilingual embeddings (baai/bge-m3) via OpenRouter API
for ALL 30,056 segments in corpus_working.parquet + strategy prototype anchors for M2.
Zero local GPU/neural model usage.
"""
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd

from openrouter_utils import STRAT_KEYS, embed_texts_async

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Multiple Polish prototype sentences per strategy for M2 (semantic similarity)
STRATEGY_PROTOTYPES = {
    "atk": [
        "Przez osiem lat waszych rządów zniszczyliście polską gospodarkę, oszukaliście wyborców i doprowadziliście kraj do ruiny.",
        "Pan minister kłamie z tej mównicy, wykazuje się skrajną niekompetencją i celowo działa na szkodę Polaków.",
        "Ten rząd jest nieudolny, skorumpowany i odpowiada za dramatyczny wzrost cen oraz kryzys w państwie.",
        "Oskarżam partię rządzącą i opozycję o hipokryzję, obłudę, łamanie prawa oraz marnowanie publicznych pieniędzy.",
        "Politycy waszej partii nie mają wstydu, sabotują ważne ustawy i realizują obce interesy zamiast dbać o obywateli.",
    ],
    "emo": [
        "Polacy drżą ze strachu o swoją przyszłość, starsi ludzie płaczą w aptekach i boją się, jak przeżyją do pierwszego.",
        "To jest dramat, tragedia i hańba, która budzi słuszny gniew i oburzenie w sercach milionów polskich rodzin.",
        "Jesteśmy dumni z naszej ojczyzny i pełną nadziei wiarą patrzymy w przyszłość, broniąc naszych dzieci przed zagrożeniem.",
        "Jak możecie spać spokojnie, widząc cierpienie, biedę, rozpacz i lęk zwykłych obywateli?",
    ],
    "aut": [
        "Według raportu Najwyższej Izby Kontroli, danych GUS oraz ekspertyz ekonomistów i Narodowego Banku Polskiego wskaźnik wzrósł o 12 procent.",
        "Zgodnie z artykułem 32 Konstytucji Rzeczypospolitej Polskiej, orzecznictwem Trybunału Konstytucyjnego oraz opinią Biura Analiz Sejmowych.",
        "Raporty Komisji Europejskiej, OECD i Światowej Organizacji Zdrowia oraz badania naukowe jednoznacznie potwierdzają tę diagnozę.",
        "Powołując się na historię Polski, dorobek naszych przodków oraz twarde dane statystyczne z ostatniego kwartału.",
    ],
    "mko": [
        "My zawsze stoimy po stronie zwykłych Polaków i ciężko pracujących rodzin, a oni bronią wyłącznie uprzywilejowanych elit i swojego układu.",
        "Wy reprezentujecie interesy wielkich korporacji i Brukseli, natomiast my bronimy polskiej suwerenności i zwykłego człowieka.",
        "Jest wyraźny podział na nas, patriotów budujących silne państwo, i na nich, którzy chcą Polskę osłabić i wyprzedać.",
    ],
    "odw": [
        "To nie jest nasza wina — obecne problemy wynikają wyłącznie z zaniedbań poprzednich rządów, pandemii, wojny oraz decyzji Unii Europejskiej.",
        "Dzisiejszy kryzys i drożyzna to skutek wieloletnich błędów naszych poprzedników oraz czynników zewnętrznych niezależnych od rządu.",
        "Nie ponosimy za to odpowiedzialności, winę ponoszą samorządy, opozycja blokująca reformy oraz błędna polityka Brukseli.",
    ],
    "uni": [
        "Pyta pan o tę konkretną sprawę, ale ja zamiast tego zapytam, dlaczego państwo trzy lata temu głosowaliście przeciwko innej ustawie.",
        "Nie będę teraz odpowiadał na te szczegóły, porozmawiajmy raczej o zupełnie innym sukcesie naszego programu i innych kwestiach.",
        "Odwraca pan uwagę, więc przypomnę zupełnie inny temat z poprzedniej kadencji zamiast odnosić się do tego pytania.",
    ],
    "leg": [
        "Ta ustawa jest absolutnie konieczna, racjonalna, odpowiedzialna i w pełni zgodna z oczekiwaniami oraz wolą polskich obywateli.",
        "Podjęliśmy jedyną słuszną i potrzebną decyzję, realizując nasz mandat wyborczy dla dobra państwa i bezpieczeństwa Polaków.",
        "Nasze rozwiązania są mądre, przemyślane, skuteczne i służą interesowi publicznemu oraz stabilnemu rozwojowi kraju.",
    ],
}

# Negative / neutral parliamentary anchors for contrastive semantic similarity margin in M2
NEUTRAL_PROTOTYPES = [
    "Wysoka Izbo, przedstawiam sprawozdanie komisji o rządowym projekcie ustawy o zmianie ustawy, wnosząc o przyjęcie poprawek redakcyjnych.",
    "Zgłaszam poprawkę do artykułu czwartego ustęp drugi, doprecyzowującą termin wejścia w życie rozporządzenia i procedurę administracyjną.",
    "Dziękuję za głos, panie marszałku, chciałbym zapytać o harmonogram prac nad rozporządzeniem wykonawczym w tej sprawie.",
]


async def main():
    out_npz = DATA_DIR / "embeddings_bge_m3.npz"
    if out_npz.exists():
        print("embeddings_bge_m3.npz already exists, skipping.")
        return

    df = pd.read_parquet(DATA_DIR / "corpus_working.parquet")
    seg_ids = df["seg_id"].tolist()
    texts = df["text"].tolist()
    print(f"Fetching external baai/bge-m3 embeddings for {len(texts):,} segments...")

    seg_emb, cost1, tok1 = await embed_texts_async(
        seg_ids, texts, model="baai/bge-m3", batch_size=64, concurrency=16
    )

    # Embed prototypes
    proto_texts = []
    proto_keys = []
    for k in STRAT_KEYS:
        for s in STRATEGY_PROTOTYPES[k]:
            proto_texts.append(s)
            proto_keys.append(k)
    for s in NEUTRAL_PROTOTYPES:
        proto_texts.append(s)
        proto_keys.append("neutral")

    proto_emb, cost2, tok2 = await embed_texts_async(
        [f"p{i}" for i in range(len(proto_texts))],
        proto_texts,
        model="baai/bge-m3",
        batch_size=64,
        concurrency=4,
    )

    np.savez_compressed(
        out_npz,
        seg_ids=np.array(seg_ids),
        embeddings=seg_emb.astype(np.float16),
        proto_keys=np.array(proto_keys),
        proto_embeddings=proto_emb.astype(np.float32),
    )
    meta = {
        "model": "baai/bge-m3",
        "n_segments": int(len(seg_ids)),
        "dim": int(seg_emb.shape[1]),
        "tokens": int(tok1 + tok2),
        "cost_usd": round(float(cost1 + cost2), 5),
    }
    with open(DATA_DIR / "embeddings_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"Saved {out_npz} | {meta}")


if __name__ == "__main__":
    asyncio.run(main())
