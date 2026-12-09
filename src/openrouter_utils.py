#!/usr/bin/env python3
"""
Reusable async OpenRouter client for batched JSON classification & external embeddings.
- Reads OPENROUTER_API_KEY from environment (never writes key to disk or prints it).
- Tracks exact tokens & costs from OpenRouter responses.
- Supports checkpointing to JSONL and automatic retry / single-item fallback.
"""
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import numpy as np

STRAT_KEYS = ["atk", "emo", "aut", "mko", "odw", "uni", "leg"]
STRAT_FULL = {
    "atk": "atak_na_przeciwnika",
    "emo": "odwolanie_do_emocji",
    "aut": "odwolanie_do_autorytetu",
    "mko": "my_kontra_oni",
    "odw": "odwracanie_odpowiedzialnosci",
    "uni": "unikanie_odpowiedzi",
    "leg": "legitymizacja_dzialan",
}

VALID_TARGETS = {
    "brak",
    "rzad_obecny",
    "partia_pis",
    "partia_ko",
    "partia_lewica",
    "partia_psl",
    "partia_konfederacja",
    "partia_kukiz15",
    "poprzednie_rzady",
    "opozycja_ogolnie",
    "ue_zagranica",
    "inne",
}

VALID_TOPICS = {
    "gospodarka",
    "polityka_zagraniczna",
    "obronnosc",
    "mieszkalnictwo",
    "bezdomnosc",
    "migracje",
    "zdrowie",
    "inne",
}

SYSTEM_PROMPT = """Jesteś ekspertem politologii i analizy dyskursu parlamentarnego (Sejm/Senat RP 2015–2022).
Oceniasz listę ponumerowanych akapitów wypowiedzi polityków (każdy ma id, partię mówcy i tekst).

Dla KAŻDEGO akapitu oceń binarnie (0 lub 1) obecność 7 strategii komunikacyjnych (wieloetykietowo — może być 0, 1 lub kilka jedynek):
- atk (Atak na przeciwnika): przypisywanie winy, podważanie kompetencji/intencji, oskarżenia, drwina lub zarzuty wobec innej partii, polityka, rządu, poprzedników lub UE. Zwykła neutralna uwaga legislacyjna bez oskarżeń = 0.
- emo (Odwołanie do emocji): wywoływanie strachu, gniewu, wstydu, współczucia, dumy lub nadziei zamiast chłodnego argumentu.
- aut (Odwołanie do autorytetu): powołanie na ekspertów, instytucje (NIK, GUS, NBP, TK, UE, WHO, sądy), raporty, twarde dane liczbowe, Konstytucję lub autorytety historyczne.
- mko (My kontra oni): wyraźny podział polaryzujący na własną grupę („my”, „Polacy”, „zwykli ludzie”) i wrogich „onych” („elity”, „układ”, „wy”).
- odw (Odwracanie odpowiedzialności): przerzucanie winy za obecne problemy na poprzedników, opozycję, UE, pandemię lub czynniki zewnętrzne w obronie własnego obozu.
- uni (Unikanie odpowiedzi): zmiana tematu, odpowiedź na inne pytanie, wykręt lub kontratak zamiast odniesienia się do zarzutu/pytania.
- leg (Legitymizacja działań): przedstawianie własnych decyzji/ustaw jako koniecznych, racjonalnych, odpowiedzialnych, słusznych lub zgodnych z wolą obywateli.

Jeśli atk=1, wskaż cel ataku (`cel`) z DOKŁADNIE jednej kategorii:
rzad_obecny | partia_pis | partia_ko | partia_lewica | partia_psl | partia_konfederacja | partia_kukiz15 | poprzednie_rzady | opozycja_ogolnie | ue_zagranica | inne
(Jeśli atk=0, ustaw cel="brak" i podmiot="").
W polu `podmiot` wpisz nazwisko konkretnego zaatakowanego polityka lub nazwę instytucji jeśli jawnie występuje w tekście (inaczej "").
W polu `temat` wskaż główny temat akapitu z: gospodarka | polityka_zagraniczna | obronnosc | mieszkalnictwo | bezdomnosc | migracje | zdrowie | inne.

Zwróć WYŁĄCZNIE poprawny JSON (bez komentarzy i markdown) w formacie:
{"items":[{"id":0,"atk":0,"emo":0,"aut":0,"mko":0,"odw":0,"uni":0,"leg":0,"cel":"brak","podmiot":"","temat":"gospodarka"}]}"""

# Reference USD prices per 1M tokens (fallback if OpenRouter omits usage.cost)
MODEL_PRICES = {
    "anthropic/claude-haiku-5.5": (0.10, 0.50),
    "anthropic/claude-sonnet-5.5": (2.00, 10.00),
    "anthropic/claude-opus-5.5": (4.00, 20.00),
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "google/gemini-3.8-flash": (0.825, 4.125),
    "google/gemini-3-flash-preview": (0.50, 3.00),
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "qwen/qwen3.7-flash": (0.03, 0.13),
    "deepseek/deepseek-v4.1-flash-1017": (0.02, 0.20),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "baai/bge-m3": (0.01, 0.0),
    "qwen/qwen3-embedding-8b": (0.01, 0.0),
}

MODEL_EXTRA_PARAMS = {
    "anthropic/claude-haiku-5.5": {"reasoning": {"effort": "none"}},
    "anthropic/claude-sonnet-5.5": {"reasoning": {"effort": "low"}},
    "anthropic/claude-opus-5.5": {"reasoning": {"effort": "low"}},
    "google/gemini-3.8-flash": {"reasoning": {"effort": "minimal"}},
    "google/gemini-3-flash-preview": {"reasoning": {"effort": "minimal"}},
    "qwen/qwen3.7-flash": {"reasoning": {"effort": "none"}},
    "deepseek/deepseek-v4.1-flash-1017": {"reasoning": {"effort": "none"}},
}


def get_api_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not k:
        raise RuntimeError("OPENROUTER_API_KEY env var is missing.")
    return k


def parse_json_response(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    s = raw.strip()
    # Strip markdown code fences
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return {"items": obj}
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Try extracting outermost JSON object or array
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    m2 = re.search(r"\[.*\]", s, re.DOTALL)
    if m2:
        try:
            arr = json.loads(m2.group(0))
            if isinstance(arr, list):
                return {"items": arr}
        except json.JSONDecodeError:
            pass
    return None


def normalize_item(raw_item: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k in STRAT_KEYS:
        v = raw_item.get(k, 0)
        try:
            out[k] = 1 if int(v) >= 1 else 0
        except (ValueError, TypeError):
            out[k] = 1 if str(v).lower() in ("true", "tak", "yes", "1") else 0
    cel = str(raw_item.get("cel", "brak") or "brak").strip().lower()
    if out["atk"] == 0:
        cel = "brak"
        podmiot = ""
    else:
        if cel not in VALID_TARGETS or cel == "brak":
            cel = "inne"
        podmiot = str(raw_item.get("podmiot", "") or "").strip()[:80]
    temat = str(raw_item.get("temat", "inne") or "inne").strip().lower()
    if temat not in VALID_TOPICS:
        temat = "inne"
    out["cel"] = cel
    out["podmiot"] = podmiot
    out["temat"] = temat
    return out


def format_batch_user_prompt(batch_rows: List[Dict[str, Any]]) -> str:
    lines = []
    for i, row in enumerate(batch_rows):
        txt = str(row["text"]).replace("\n", " ").strip()
        if len(txt) > 1200:
            txt = txt[:1200] + "..."
        party = row.get("party_major", "?")
        status = row.get("status_resolved", "?")
        yr = row.get("year", "?")
        lines.append(f"[{i}] ({party}, {status}, {yr}): {txt}")
    return "Oceń poniższe akapity i zwróć JSON z dokładnie " + str(len(batch_rows)) + " elementami w polu items:\n\n" + "\n\n".join(lines)


async def _call_chat_once(
    client: httpx.AsyncClient,
    model: str,
    batch_rows: List[Dict[str, Any]],
    max_tokens: int = 1400,
) -> Tuple[Optional[Dict[int, Dict[str, Any]]], int, int, float]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_batch_user_prompt(batch_rows)},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if model in MODEL_EXTRA_PARAMS:
        payload.update(MODEL_EXTRA_PARAMS[model])

    for attempt in range(4):
        try:
            resp = await client.post(
                "https://openrouter.ai/api/v1/chat/completions",
                json=payload,
                timeout=60.0,
            )
            if resp.status_code == 200:
                j = resp.json()
                u = j.get("usage") or {}
                pin = int(u.get("prompt_tokens", 0) or 0)
                pout = int(u.get("completion_tokens", 0) or 0)
                cost = u.get("cost")
                if cost is None:
                    pr_in, pr_out = MODEL_PRICES.get(model, (0.10, 0.40))
                    cost = (pin * pr_in + pout * pr_out) / 1e6
                else:
                    cost = float(cost)
                content = (j["choices"][0]["message"].get("content") or "").strip()
                parsed = parse_json_response(content)
                if parsed and isinstance(parsed.get("items"), list):
                    mapped = {}
                    for idx_pos, item in enumerate(parsed["items"]):
                        if not isinstance(item, dict):
                            continue
                        try:
                            iid = int(item.get("id", idx_pos))
                        except (ValueError, TypeError):
                            iid = idx_pos
                        if 0 <= iid < len(batch_rows):
                            mapped[iid] = normalize_item(item)
                    if len(mapped) >= max(1, len(batch_rows) - 1):
                        return mapped, pin, pout, cost
                # Invalid JSON -> brief retry
                await asyncio.sleep(0.5 * (attempt + 1))
            elif resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(1.5 * (2**attempt))
            else:
                await asyncio.sleep(1.0 * (attempt + 1))
        except Exception:
            await asyncio.sleep(1.5 * (2**attempt))
    return None, 0, 0, 0.0


async def classify_rows_async(
    rows: List[Dict[str, Any]],
    model: str,
    checkpoint_path: Path,
    batch_size: int = 6,
    concurrency: int = 25,
    max_tokens_per_item: int = 130,
) -> Dict[str, Any]:
    """Classify rows with checkpointing, returning summary stats."""
    done_ids = set()
    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        done_ids.add(rec["seg_id"])
                    except Exception:
                        pass

    todo = [r for r in rows if r["seg_id"] not in done_ids]
    print(f"[{model}] Total={len(rows):,}, already_done={len(done_ids):,}, todo={len(todo):,}")
    if not todo:
        return {"model": model, "processed": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "elapsed_s": 0.0}

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()

    stats = {"processed": 0, "failed": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0}
    t0 = time.time()

    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://parlamint-attacks.local",
        "X-Title": "ParlaMint-PL Political Attacks Study",
    }

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=concurrency + 10)) as client:
        out_fh = open(checkpoint_path, "a", encoding="utf-8")

        async def handle_batch(b_idx: int, batch: List[Dict[str, Any]]):
            async with sem:
                mapped, pin, pout, cost = await _call_chat_once(
                    client, model, batch, max_tokens=max(400, batch_size * max_tokens_per_item)
                )
                stats["tokens_in"] += pin
                stats["tokens_out"] += pout
                stats["cost_usd"] += cost

                results_to_write = []
                missing = []
                for i, row in enumerate(batch):
                    if mapped and i in mapped:
                        rec = {"seg_id": row["seg_id"], "model": model, **mapped[i]}
                        results_to_write.append(rec)
                    else:
                        missing.append(row)

                # Fallback single-item calls for any dropped segment
                for mrow in missing:
                    m2, pin2, pout2, cost2 = await _call_chat_once(client, model, [mrow], max_tokens=300)
                    stats["tokens_in"] += pin2
                    stats["tokens_out"] += pout2
                    stats["cost_usd"] += cost2
                    if m2 and 0 in m2:
                        results_to_write.append({"seg_id": mrow["seg_id"], "model": model, **m2[0]})
                    else:
                        stats["failed"] += 1

                async with write_lock:
                    for rec in results_to_write:
                        out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_fh.flush()
                    stats["processed"] += len(results_to_write)
                    if (b_idx + 1) % max(1, len(batches) // 10) == 0 or b_idx == len(batches) - 1:
                        el = time.time() - t0
                        rate = stats["processed"] / max(el, 0.1)
                        print(
                            f"  [{model}] {stats['processed']:,}/{len(todo):,} "
                            f"({100*stats['processed']/len(todo):.1f}%) | "
                            f"{rate:.1f} seg/s | fail={stats['failed']} | cost=${stats['cost_usd']:.4f} | {el:.1f}s",
                            flush=True,
                        )

        try:
            await asyncio.gather(*(handle_batch(i, b) for i, b in enumerate(batches)))
        finally:
            out_fh.close()

    stats["elapsed_s"] = round(time.time() - t0, 2)
    stats["model"] = model
    return stats


async def embed_texts_async(
    seg_ids: List[str],
    texts: List[str],
    model: str = "baai/bge-m3",
    batch_size: int = 64,
    concurrency: int = 16,
) -> Tuple[np.ndarray, float, int]:
    """Fetch external embeddings via OpenRouter API."""
    n = len(texts)
    batches = [(i, min(i + batch_size, n)) for i in range(0, n, batch_size)]
    sem = asyncio.Semaphore(concurrency)
    out_chunks: Dict[int, np.ndarray] = {}
    tot_tokens = 0
    tot_cost = 0.0
    t0 = time.time()

    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(headers=headers, limits=httpx.Limits(max_connections=concurrency + 5)) as client:
        async def do_chunk(start: int, end: int, b_idx: int):
            nonlocal tot_tokens, tot_cost
            clean_texts = [str(t).replace("\n", " ").strip()[:1800] or "brak" for t in texts[start:end]]
            async with sem:
                for attempt in range(5):
                    try:
                        r = await client.post(
                            "https://openrouter.ai/api/v1/embeddings",
                            json={"model": model, "input": clean_texts},
                            timeout=60.0,
                        )
                        if r.status_code == 200:
                            j = r.json()
                            data = sorted(j["data"], key=lambda x: x["index"])
                            mat = np.array([d["embedding"] for d in data], dtype=np.float32)
                            out_chunks[start] = mat
                            u = j.get("usage") or {}
                            pt = int(u.get("prompt_tokens", 0) or 0)
                            tot_tokens += pt
                            c = u.get("cost")
                            if c is None:
                                pr_in, _ = MODEL_PRICES.get(model, (0.01, 0.0))
                                c = pt * pr_in / 1e6
                            tot_cost += float(c)
                            if (b_idx + 1) % max(1, len(batches) // 8) == 0 or b_idx == len(batches) - 1:
                                print(
                                    f"  [EMB {model}] {len(out_chunks)}/{len(batches)} batches | "
                                    f"tokens={tot_tokens:,} | cost=${tot_cost:.4f} | {time.time()-t0:.1f}s",
                                    flush=True,
                                )
                            return
                        elif r.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(1.5 * (2**attempt))
                        else:
                            await asyncio.sleep(1.0 * (attempt + 1))
                    except Exception:
                        await asyncio.sleep(1.5 * (2**attempt))
                raise RuntimeError(f"Embedding batch {start}:{end} failed after retries")

        await asyncio.gather(*(do_chunk(s, e, i) for i, (s, e) in enumerate(batches)))

    full = np.vstack([out_chunks[s] for s, _ in batches])
    # L2 normalize
    norms = np.linalg.norm(full, axis=1, keepdims=True)
    full = full / np.clip(norms, 1e-8, None)
    return full, tot_cost, tot_tokens
