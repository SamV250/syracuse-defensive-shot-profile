"""Render every page of every scouting PDF to docs/previews/*.png (used by the README and for visual QA).

Needs pypdfium2 (see requirements-dev.txt).  Usage: python3 render_previews.py
"""
import pypdfium2 as pdfium

import config as C


def main(scale=1.6):
    out = C.DOCS / "previews"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()
    for pdf in sorted(C.OUT.glob("scouting_*.pdf")):
        doc = pdfium.PdfDocument(str(pdf))
        for i in range(len(doc)):
            img = doc[i].render(scale=scale).to_pil()
            f = out / f"{pdf.stem}_p{i+1}.png"
            img.save(f)
            print("wrote", f, img.size)


if __name__ == "__main__":
    main()
