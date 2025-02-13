"""Clean parsing of OnChainMind PDF text into structured records.

Each PDF contains repeating Chrome print headers (timestamp + URL +
'page X/N'). We strip those, extract the slug from the URL, the article
title, the 'Insights at a Glance' bullets (which are the most distilled
takeaways), and the cleaned body text.
"""
from __future__ import annotations
import os
import re
import sys
import json
import glob

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ART_DIR = os.path.join(os.path.dirname(__file__), "articles")

# Chrome print header looks like: "5/6/26, 2:01 AM On-Chain Mind"
HEADER_RE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s*On-Chain Mind\s*$",
                       re.MULTILINE)
# URL line: "https://onchainmind.io/article?id=... <pagenum>/<total>"
URL_RE = re.compile(r"https://onchainmind\.io/article\?id=([\w-]+)\s*\d+/\d+",
                    re.MULTILINE)
# Page-only footer: "5/6/26, 2:01 AM On-Chain Mind  https://onchainmind.io/article?id=... N/M"
COMBINED_FOOTER = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4},\s*\d{1,2}:\d{2}\s*[AP]M\s*On-Chain Mind\s*"
    r"https://onchainmind\.io/article\?id=[\w-]+\s*\d+/\d+",
    re.MULTILINE,
)


def clean_text(raw: str) -> str:
    text = COMBINED_FOOTER.sub("", raw)
    text = HEADER_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = re.sub(r"https://onchainmind\.io/[^\s]*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_slug(raw: str) -> str | None:
    m = URL_RE.search(raw)
    if m:
        return m.group(1)
    return None


def extract_insights(raw: str) -> list[str]:
    """Pull the 'INSIGHTS AT A GLANCE' bullet section."""
    m = re.search(r"INSIGHTS AT A GLANCE\s*(.+?)(?=\n[A-Z]{2,}|\Z)",
                  raw, re.DOTALL)
    if not m:
        return []
    block = m.group(1)
    # Bullets typically start with "Topic: …" pattern
    # Split on the next section header or excessive whitespace
    block = re.split(r"\n[A-Z][A-Z ]{4,}\n", block, maxsplit=1)[0]
    # The bullet items can be detected by "Capitalised Heading: text" pattern
    bullets = re.findall(r"([A-Z][A-Za-z &/\-’']+):\s*([^\n][^A-Z]+?(?=\s[A-Z][A-Za-z &/\-’']+:|\Z))",
                         block)
    out = []
    for head, body in bullets:
        head = head.strip()
        body = re.sub(r"\s+", " ", body).strip().rstrip(".") + "."
        if 5 < len(head) < 80 and 20 < len(body) < 600:
            out.append({"heading": head, "body": body})
    return out


def extract_title(raw: str) -> str:
    """The title appears just after the section tag (e.g. 'MARKET ANALYSIS')
    on the first page."""
    # Strip page headers and look for the FIRST chunky line after section
    cleaned = clean_text(raw)
    # Section tags we've seen
    m = re.search(r"(?:MARKET ANALYSIS|ON-CHAIN ANALYSIS|TECHNICAL ANALYSIS|"
                  r"MACRO|STRATEGY|CYCLE ANALYSIS|EDUCATIONAL|RESEARCH|"
                  r"DERIVATIVES)\s+(.{10,150}?)\s+(?:Tom|Anton|by\s|·)",
                  cleaned)
    if m:
        return m.group(1).strip()
    # Fallback: try to use slug
    slug = extract_slug(raw)
    if slug:
        return slug.replace("-", " ").title()
    return "Untitled"


def parse_pdf_record(rec: dict) -> dict:
    raw = rec["text"]
    slug = extract_slug(raw)
    title = extract_title(raw)
    insights = extract_insights(raw)
    cleaned = clean_text(raw)
    return {
        "file": rec["file"],
        "slug": slug,
        "title": title,
        "insights": insights,
        "n_pages": rec["n_pages"],
        "n_chars_clean": len(cleaned),
        "text_clean": cleaned,
    }


def main():
    files = sorted(glob.glob(os.path.join(ART_DIR, "On-Chain*.json")))
    parsed = []
    seen_slugs = set()
    for f in files:
        with open(f, encoding="utf-8") as fp:
            rec = json.load(fp)
        p = parse_pdf_record(rec)
        # Detect duplicates by slug
        if p["slug"] in seen_slugs:
            p["dup"] = True
        seen_slugs.add(p["slug"])
        parsed.append(p)

    # Write parsed
    out_path = os.path.join(ART_DIR, "_parsed.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)

    # Print structured listing
    print(f"Parsed {len(parsed)} articles ({len(seen_slugs)} unique slugs)\n")
    for p in parsed:
        dup_marker = " [DUP]" if p.get("dup") else ""
        print(f"{p['file']}: {p['title']}{dup_marker}")
        print(f"  slug: {p['slug']}")
        for ins in p["insights"][:3]:
            print(f"    • {ins['heading']}: {ins['body'][:120]}")
        print()


if __name__ == "__main__":
    main()
