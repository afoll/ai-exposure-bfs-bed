"""Dump text from a PDF to stdout for literature-card extraction.

Usage: python code/extract_pdf_text.py papers/<file>.pdf [first_page] [last_page]
Pages are 1-indexed and inclusive. Omit range to dump the whole document.
This is a Phase 1 utility only; not part of the analysis pipeline.
"""

import sys

from pypdf import PdfReader

# Windows consoles default to cp1252; PDF text routinely contains ligatures,
# em-dashes, and math glyphs. Force UTF-8 so extraction never aborts.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    path = sys.argv[1]
    reader = PdfReader(path)
    n = len(reader.pages)
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    last = int(sys.argv[3]) if len(sys.argv) > 3 else n
    last = min(last, n)
    print(f"### {path} — {n} pages total; showing {first}-{last}")
    for i in range(first - 1, last):
        print(f"\n----- page {i + 1} -----")
        print(reader.pages[i].extract_text() or "[no extractable text]")


if __name__ == "__main__":
    main()
