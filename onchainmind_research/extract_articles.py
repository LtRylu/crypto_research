"""Extract text from OnChainMind PDF articles, save as JSON."""
from __future__ import annotations
import os
import sys
import json
import glob

import pypdf

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PDF_DIR = r"C:\Users\iirya\Desktop\Desktop\Projects\crypto_research\OnChainMind"
OUT_DIR = os.path.join(os.path.dirname(__file__), "articles")
os.makedirs(OUT_DIR, exist_ok=True)


def extract(pdf_path: str) -> dict:
    reader = pypdf.PdfReader(pdf_path)
    pages = []
    for p in reader.pages:
        try:
            pages.append(p.extract_text() or "")
        except Exception as e:
            pages.append(f"[extraction error: {e}]")
    full = "\n\n".join(pages)
    # First non-trivial line is usually the title
    title = next((ln.strip() for ln in full.splitlines()
                  if 8 < len(ln.strip()) < 150), os.path.basename(pdf_path))
    return {
        "file": os.path.basename(pdf_path),
        "title": title,
        "n_pages": len(pages),
        "text": full,
    }


def main():
    pdfs = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
    print(f"Found {len(pdfs)} PDFs")
    out = []
    for pdf in pdfs:
        try:
            d = extract(pdf)
            out_path = os.path.join(OUT_DIR, os.path.basename(pdf).replace(".pdf", ".json"))
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(d, f, indent=2, ensure_ascii=False)
            out.append(d)
            print(f"  {d['file']}: {d['n_pages']} pages, {len(d['text'])} chars — {d['title'][:60]}")
        except Exception as e:
            print(f"  {pdf}: ERR {e}")
    # Summary index
    idx_path = os.path.join(OUT_DIR, "_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump([{"file": d["file"], "title": d["title"], "n_pages": d["n_pages"],
                    "n_chars": len(d["text"])} for d in out], f, indent=2)
    print(f"\nIndex written to {idx_path}")


if __name__ == "__main__":
    main()
