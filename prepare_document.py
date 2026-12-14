"""Extract the full article and its author-written abstract from the bundled PDF."""
import re
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "data/lost_in_the_middle.pdf"


def reflow(text):
    text = re.sub(r"(?<=[A-Za-z])[-‐]\s*\n\s*(?=[a-z])", "", text)
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"\d{1,3}", line)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def extract():
    reader = PdfReader(PDF)
    pages = [page.extract_text() or "" for page in reader.pages]
    first = pages[0]
    title = "Lost in the Middle: How Language Models Use Long Contexts"
    if title not in first or "Abstract" not in first or "1 Introduction" not in first:
        raise ValueError("The source PDF layout changed; inspect it before extracting.")
    abstract = first.split("Abstract", 1)[1].split("1 Introduction", 1)[0]
    body = first.split("1 Introduction", 1)[1]
    last_main_page = pages[10].split("Acknowledgments", 1)[0] if len(pages) > 10 else ""
    # Keep the article body and its experimental appendices, omitting bibliography pages.
    body_pages = [body, *pages[1:10], last_main_page, *pages[14:]]
    clean_pages = []
    for page in body_pages:
        page = page.replace(title, " ")
        page = re.sub(r"Transactions of the Association for Computational Linguistics[^\n]*", " ", page)
        page = re.sub(r"©\s*2024 Association for Computational Linguistics[^\n]*", " ", page)
        page = re.sub(r"∗Work partially completed as an intern at Samaya AI\.?", " ", page)
        page = re.sub(r"Action Editor:.*?(?:Published|2/2024)\.?", " ", page)
        page = re.sub(r"https?://doi\.org/\S+", " ", page)
        page = re.sub(r"2/2024\.?\s*c⃝?\s*2024 Association for Computational Linguistics\.?\s*Distributed under a CC-BY 4\.0 license\.?", " ", page)
        clean = reflow(page)
        if clean:
            clean_pages.append(clean)
    document = "\n\n".join(clean_pages).strip()
    reference = reflow(abstract)
    if len(document.split()) < 3000 or len(reference.split()) < 100:
        raise ValueError(f"Unexpected extraction size ({len(document.split())} words); verify page/column extraction.")
    (ROOT / "data/document.txt").write_text(document + "\n", encoding="utf-8")
    (ROOT / "data/reference.txt").write_text(reference + "\n", encoding="utf-8")
    print(f"Pages: {len(reader.pages)} | Source words: {len(document.split()):,} | Reference words: {len(reference.split())}")


if __name__ == "__main__":
    extract()
