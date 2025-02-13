"""Analyze OnChainMind transcripts for indicator ideas.

Approach:
1. Build a vocabulary of known on-chain / market-structure indicators.
2. For each transcript, find sentences that mention an indicator + number
   (a threshold, level, or percentage).
3. Group findings by metric, with source video.
4. Rank by frequency and specificity (numeric thresholds = more useful).
"""
from __future__ import annotations
import json
import os
import re
import sys
import glob
from collections import defaultdict, Counter

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(__file__)
TRANS_DIR = os.path.join(ROOT, "transcripts")

# Indicators to look for. Use regex word boundaries; lower-case match.
# Keys are display names; values are alternative spellings / regex variants.
INDICATORS = {
    "MVRV": [r"\bmvrv(?:-?z)?\b", r"\bmarket value to realized value\b"],
    "NUPL": [r"\bnupl\b", r"net unrealized profit", r"net unrealized loss"],
    "SOPR": [r"\bsopr\b", r"\basopr\b", r"spent output profit ratio"],
    "Realized Price": [r"realized price", r"realized cap"],
    "Puell Multiple": [r"puell multiple"],
    "Hash Ribbons": [r"hash ribbons?"],
    "CDD / Dormancy": [r"coin days destroyed", r"\bcdd\b", r"dormancy"],
    "Reserve Risk": [r"reserve risk"],
    "Stock-to-Flow": [r"stock[- ]to[- ]flow", r"\bs2f\b"],
    "Pi Cycle": [r"pi cycle"],
    "200WMA / Mayer": [r"200[- ]?week moving average", r"\b200wma\b",
                       r"mayer multiple"],
    "Funding Rate": [r"funding rate"],
    "Open Interest": [r"open interest"],
    "LTH / STH": [r"long[- ]term holders?", r"short[- ]term holders?",
                  r"\blth\b", r"\bsth\b"],
    "Cost Basis": [r"cost basis", r"realized price of"],
    "Active Addresses": [r"active addresses"],
    "Exchange Flows": [r"exchange inflows?", r"exchange outflows?",
                       r"exchange reserves?", r"netflow"],
    "Liquidations": [r"liquidations?", r"leverage flush"],
    "MSTR / NAV": [r"\bmstr\b", r"\bmnav\b", r"strategy.* nav"],
    "Realized Loss / Profit": [r"realized loss", r"realized profit"],
    "Whale": [r"\bwhales?\b"],
    "Miners": [r"miners?", r"hash rate", r"hashrate", r"hash price"],
    "Global Liquidity": [r"global liquidity", r"\bm2\b"],
    "Fear & Greed": [r"fear and greed", r"fear & greed"],
    "Bull / Bear Score": [r"bull[- ]?bear", r"bull score", r"bear score"],
    "RHODL": [r"\brhodl\b"],
    "Spent Output Age Bands": [r"spent output age", r"\bsoab\b", r"hodl waves"],
}


def load_transcripts() -> list[dict]:
    out = []
    for f in sorted(glob.glob(os.path.join(TRANS_DIR, "*.json"))):
        with open(f, encoding="utf-8") as fp:
            d = json.load(fp)
        if d.get("status") != "ok" or not d.get("segments"):
            continue
        text = " ".join(s["text"] for s in d["segments"])
        # Normalize whitespace and unicode
        text = re.sub(r"\s+", " ", text).strip()
        out.append({"id": d["id"], "title": d["title"], "text": text})
    return out


def split_sentences(text: str) -> list[str]:
    """Crude sentence splitter — transcripts have inconsistent punctuation."""
    text = re.sub(r"([.!?])\s+", r"\1<S>", text)
    text = re.sub(r"(?<=[a-z])(?=[A-Z])", "<S>", text)  # camelCase boundary
    parts = [p.strip() for p in text.split("<S>") if p.strip()]
    # Filter junk
    return [p for p in parts if 8 <= len(p.split()) <= 80]


def find_mentions(transcripts: list[dict]) -> dict[str, list[dict]]:
    """For each indicator, return list of {video, sentence} mentions."""
    findings = defaultdict(list)
    for t in transcripts:
        sents = split_sentences(t["text"])
        for sent in sents:
            sl = sent.lower()
            for name, patterns in INDICATORS.items():
                for p in patterns:
                    if re.search(p, sl):
                        findings[name].append({
                            "video": t["title"],
                            "id": t["id"],
                            "sentence": sent,
                        })
                        break
    return findings


# Match a number+context pattern: a numeric value optionally with $, %, K, M
NUMERIC_RE = re.compile(
    r"(\$\s*\d[\d,\.]*\s*(?:[KMB]|thousand|million|billion)?|"
    r"\d+\.?\d*\s*%|"
    r"\b\d+\.?\d*\s*(?:standard deviations?|sd|sigma|x)\b|"
    r"\b\d{1,3}(?:,\d{3})+\b|"
    r"\b\d+\.\d+\b)",
    re.IGNORECASE,
)


def find_quantitative(findings: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Filter to mentions that contain numeric thresholds — more useful."""
    out = defaultdict(list)
    for name, mentions in findings.items():
        for m in mentions:
            nums = NUMERIC_RE.findall(m["sentence"])
            if nums:
                out[name].append({**m, "numbers": nums})
    return out


def main():
    transcripts = load_transcripts()
    print(f"Analyzing {len(transcripts)} transcripts "
          f"({sum(len(t['text']) for t in transcripts):,} chars)")
    print()

    findings = find_mentions(transcripts)
    quant = find_quantitative(findings)

    # Frequency table
    print("=" * 80)
    print("INDICATOR MENTION FREQUENCY")
    print("=" * 80)
    rows = sorted(findings.items(), key=lambda x: -len(x[1]))
    for name, mentions in rows:
        n_videos = len(set(m["id"] for m in mentions))
        n_quant = len(quant.get(name, []))
        print(f"  {name:<28} mentions={len(mentions):>4}  "
              f"videos={n_videos:>3}  with numbers={n_quant:>3}")

    # Save indicator -> mentions mapping for hand-review
    out_path = os.path.join(ROOT, "findings.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"all": dict(findings), "quantitative": dict(quant)},
                  f, indent=2, ensure_ascii=False)
    print()
    print(f"Saved full mappings to {out_path}")

    # Print top quantitative excerpts per indicator (most informative)
    print()
    print("=" * 80)
    print("TOP QUANTITATIVE EXCERPTS PER INDICATOR")
    print("=" * 80)
    for name, mentions in sorted(quant.items(), key=lambda x: -len(x[1]))[:15]:
        print(f"\n--- {name} ({len(mentions)} numeric mentions) ---")
        # Dedup by sentence
        seen = set()
        printed = 0
        for m in mentions:
            key = m["sentence"][:80]
            if key in seen:
                continue
            seen.add(key)
            print(f"  • [{m['video'][:50]}]")
            print(f"    \"{m['sentence']}\"")
            printed += 1
            if printed >= 5:
                break


if __name__ == "__main__":
    main()
