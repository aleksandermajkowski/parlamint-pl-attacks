#!/usr/bin/env python3
"""
Step 1: Parse ParlaMint-PL 5.0 TEI XML + TSV metadata into clean Parquet tables.
Outputs:
  - data/segments_all.parquet : all non-chair <seg> paragraphs with full metadata & CAP topic
  - data/speakers.parquet     : speaker directory (for mapping politician targets -> party in RQ3)
  - data/corpus_summary.json  : summary stats
"""
import csv
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
TEI_DIR = ROOT / "data" / "ParlaMint-PL.TEI"
TXT_DIR = ROOT / "data" / "ParlaMint-PL.txt"
OUT_DIR = ROOT / "data"

NS = {"t": "http://www.tei-c.org/ns/1.0"}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"

TOPIC_CODE_TO_EN = {
    "argic": "Agriculture",
    "civil": "Civil Rights",
    "cultu": "Culture",
    "defen": "Defense",
    "domes": "Domestic Commerce",
    "educa": "Education",
    "energ": "Energy",
    "envir": "Environment",
    "trade": "Foreign Trade",
    "gover": "Government Operations",
    "healt": "Health",
    "housi": "Housing",
    "immig": "Immigration",
    "inter": "International Affairs",
    "labor": "Labor",
    "lawcr": "Law and Crime",
    "macro": "Macroeconomics",
    "mixed": "Mix",
    "other": "Other",
    "lands": "Public Lands",
    "welfa": "Social Welfare",
    "techn": "Technology",
    "trans": "Transportation",
}

TOPIC_GROUP_MAP = {
    "macro": "gospodarka",
    "labor": "gospodarka",
    "domes": "gospodarka",
    "inter": "polityka_zagraniczna",
    "defen": "obronnosc",  # combined with inter in extended variant
    "housi": "mieszkalnictwo",
    "immig": "migracje",
    "healt": "zdrowie",
}

# Keywords for homelessness case study (Polish stems)
HOMELESS_RE = re.compile(
    r"\b("
    r"bezdomn\w*|"
    r"noclegown\w*|"
    r"ogrzewalni\w*|"
    r"schronisk\w*\s+(?:dla\s+)?(?:os[oó]b\s+)?bezdomn\w*|"
    r"kryzys\w*\s+bezdomno\w*|"
    r"wychodzeni\w*\s+z\s+bezdomno\w*|"
    r"eksmisj\w*\s+na\s+bruk|"
    r"na\s+bruk\b|"
    r"mieszkan\w*\s+(?:chronion\w*|treningow\w*|socjaln\w*)"
    r")",
    re.IGNORECASE,
)

# Strict homelessness regex (excluding broader mieszkania socjalne unless bezdomn* present)
HOMELESS_STRICT_RE = re.compile(
    r"\b("
    r"bezdomn\w*|"
    r"noclegown\w*|"
    r"ogrzewalni\w*|"
    r"eksmisj\w*\s+na\s+bruk"
    r")",
    re.IGNORECASE,
)


def parse_speakers() -> pd.DataFrame:
    tree = etree.parse(str(TEI_DIR / "ParlaMint-PL-listPerson.xml"))
    rows = []
    for p in tree.xpath("//t:person", namespaces=NS):
        pid = p.get(XML_ID, "")
        surnames = [x.text.strip() for x in p.xpath("t:persName/t:surname", namespaces=NS) if x.text]
        forenames = [x.text.strip() for x in p.xpath("t:persName/t:forename", namespaces=NS) if x.text]
        surname = " ".join(surnames)
        forename = " ".join(forenames)
        full_name = f"{forename} {surname}".strip()
        sex_el = p.xpath("t:sex/@value", namespaces=NS)
        sex = sex_el[0] if sex_el else ""

        parties = []
        is_gov = False
        ministries = []
        for aff in p.xpath("t:affiliation", namespaces=NS):
            ref = (aff.get("ref") or "").lstrip("#")
            role = aff.get("role") or ""
            if ref.startswith("party."):
                parties.append(ref.replace("party.", ""))
            if ref == "government.PL" or role == "minister":
                is_gov = True
                mnames = [m.text.strip() for m in aff.xpath("t:orgName", namespaces=NS) if m.text]
                if mnames:
                    ministries.append(mnames[0])

        rows.append(
            {
                "speaker_id": pid,
                "forename": forename,
                "surname": surname,
                "full_name": full_name,
                "sex": sex,
                "parties_all": "|".join(dict.fromkeys(parties)),
                "primary_party": parties[-1] if parties else "",
                "ever_gov_member": is_gov,
                "ministries": "|".join(dict.fromkeys(ministries)),
            }
        )
    return pd.DataFrame(rows)


def parse_one_xml(xml_path_str: str):
    xml_path = Path(xml_path_str)
    rel = xml_path.relative_to(TEI_DIR)
    meta_tsv = TXT_DIR / rel.parent / (xml_path.stem + "-meta.tsv")

    meta_by_uid = {}
    if meta_tsv.exists():
        with open(meta_tsv, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                meta_by_uid[row["ID"]] = row

    parser = etree.XMLParser(recover=True, remove_blank_text=False)
    tree = etree.parse(str(xml_path), parser)
    root = tree.getroot()

    date_els = root.xpath("//t:settingDesc//t:date/@when", namespaces=NS)
    doc_date = date_els[0] if date_els else xml_path.stem.split("_")[1][:10]

    records = []
    for u in root.xpath("//t:body//t:u", namespaces=NS):
        uid = u.get(XML_ID, "")
        ana = u.get("ana", "")
        who = (u.get("who") or "").lstrip("#")

        # Skip chair (marszałek / prowadzący obrady)
        if "#chair" in ana:
            continue

        # Extract topic code from ana attribute
        m_top = re.search(r"topic:([a-z]+)", ana)
        topic_code = m_top.group(1) if m_top else "other"

        role_tag = "regular" if "#regular" in ana else ("guest" if "#guest" in ana else "other")

        meta = meta_by_uid.get(uid, {})
        if meta.get("Speaker_role") == "Przewodniczący":
            continue

        party = meta.get("Speaker_party", "-")
        party_status = meta.get("Party_status", "-")
        party_orient = meta.get("Party_orientation", "-")
        speaker_mp = meta.get("Speaker_MP", "-")
        speaker_min = meta.get("Speaker_minister", "-")
        speaker_name = meta.get("Speaker_name", who)
        body = meta.get("Body", "Sejm" if "sejm" in xml_path.stem else "Senat")
        term = meta.get("Term", "")
        date_val = meta.get("Date", doc_date)

        segs = u.xpath("t:seg", namespaces=NS)
        n_segs_in_utt = len(segs)
        for idx, seg in enumerate(segs):
            seg_id = seg.get(XML_ID, f"{uid}.seg{idx+1}")
            # Collect only text inside seg (excluding nested editorial notes if any)
            txt = " ".join("".join(seg.itertext()).split())
            if not txt:
                continue
            words = txt.split()
            n_words = len(words)

            is_homeless_strict = bool(HOMELESS_STRICT_RE.search(txt))
            is_homeless_broad = bool(HOMELESS_RE.search(txt))

            records.append(
                {
                    "seg_id": seg_id,
                    "utt_id": uid,
                    "seg_idx": idx,
                    "n_segs_in_utt": n_segs_in_utt,
                    "date": date_val,
                    "year": int(date_val[:4]) if len(date_val) >= 4 and date_val[:4].isdigit() else 0,
                    "body": body,
                    "term": term,
                    "speaker_id": who,
                    "speaker_name": speaker_name,
                    "speaker_role": role_tag,
                    "speaker_mp": speaker_mp,
                    "speaker_minister": speaker_min,
                    "party_raw": party,
                    "party_status": party_status,
                    "party_orientation": party_orient,
                    "topic_code": topic_code,
                    "topic_en": TOPIC_CODE_TO_EN.get(topic_code, "Other"),
                    "topic_group": TOPIC_GROUP_MAP.get(topic_code, "inne"),
                    "is_homeless_strict": is_homeless_strict,
                    "is_homeless_broad": is_homeless_broad,
                    "n_words": n_words,
                    "text": txt,
                }
            )
    return records


def main():
    print("Parsing speaker metadata...")
    speakers_df = parse_speakers()
    speakers_df.to_parquet(OUT_DIR / "speakers.parquet", index=False)
    print(f"Saved {len(speakers_df)} speakers.")

    xml_files = sorted(glob.glob(str(TEI_DIR / "20*" / "ParlaMint-PL_*.xml")))
    print(f"Found {len(xml_files)} sitting XML files. Parsing in parallel...")

    all_records = []
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as ex:
        for batch in ex.map(parse_one_xml, xml_files, chunksize=8):
            all_records.extend(batch)

    df = pd.DataFrame(all_records)
    print(f"Parsed {len(df):,} non-chair segments across {df['utt_id'].nunique():,} utterances.")

    # Enrich missing party_raw ('-') carefully ONLY when speaker has an unambiguous single party in listPerson
    # OR is a Minister in 2015-2022 (keep original party_raw untouched for auditability!)
    sp_map = speakers_df.set_index("speaker_id").to_dict(orient="index")
    party_resolved = []
    status_resolved = []
    for pid, p_raw, p_stat, s_min in zip(
        df["speaker_id"], df["party_raw"], df["party_status"], df["speaker_minister"]
    ):
        if p_raw != "-" and p_raw != "":
            party_resolved.append(p_raw)
            status_resolved.append(p_stat)
        else:
            info = sp_map.get(pid, {})
            prim = info.get("primary_party", "")
            ever_gov = info.get("ever_gov_member", False)
            if prim:
                party_resolved.append(prim)
                status_resolved.append("Coalition" if prim == "PiS" else "Opposition")
            elif s_min == "Minister" or ever_gov:
                party_resolved.append("Rząd_PiS")
                status_resolved.append("Coalition")
            else:
                party_resolved.append("Inni/Niezrzeszeni")
                status_resolved.append(p_stat if p_stat != "-" else "Unknown")

    df["party_resolved"] = party_resolved
    df["status_resolved"] = status_resolved

    # Major parliamentary groups for clean analysis
    major_parties = {"PiS", "KO", "Lewica", "KP-PSL", "Kukiz15", "Konfederacja"}
    df["party_major"] = df["party_resolved"].where(
        df["party_resolved"].isin(major_parties),
        df["party_resolved"].map(lambda x: "PiS" if x == "Rząd_PiS" else "Inni"),
    )

    df.to_parquet(OUT_DIR / "segments_all.parquet", index=False)
    print(f"Saved data/segments_all.parquet ({len(df):,} rows)")

    # Print compact diagnostic summary
    target_groups = {"gospodarka", "polityka_zagraniczna", "obronnosc", "mieszkalnictwo", "migracje", "zdrowie"}
    sub = df[(df["topic_group"].isin(target_groups)) & (df["n_words"] >= 15)]
    sub_major = sub[sub["party_major"].isin(major_parties)]

    summary = {
        "total_non_chair_segments": int(len(df)),
        "total_non_chair_utterances": int(df["utt_id"].nunique()),
        "segments_ge15_words": int((df["n_words"] >= 15).sum()),
        "target_topics_ge15_words": int(len(sub)),
        "target_topics_major_parties_ge15_words": int(len(sub_major)),
        "homeless_strict_all_ge15": int(((df["is_homeless_strict"]) & (df["n_words"] >= 15)).sum()),
        "homeless_broad_all_ge15": int(((df["is_homeless_broad"]) & (df["n_words"] >= 15)).sum()),
        "by_topic_group_ge15": sub["topic_group"].value_counts().to_dict(),
        "by_party_major_in_target_ge15": sub["party_major"].value_counts().to_dict(),
        "by_party_raw_in_target_ge15": sub["party_raw"].value_counts().head(12).to_dict(),
        "by_year_in_target_ge15": sub["year"].value_counts().sort_index().to_dict(),
    }
    with open(OUT_DIR / "corpus_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
