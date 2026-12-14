"""Paragraph-first packing with sentence/word fallback, never character truncation."""
import re


def split_to_fit(text, fits):
    if fits(text):
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1:
        return [piece for sentence in sentences for piece in split_to_fit(sentence, fits)]
    words = text.split()
    if len(words) <= 1:
        raise ValueError("A single word cannot fit the token budget. Increase the context or inspect the document.")
    middle = len(words) // 2
    return split_to_fit(" ".join(words[:middle]), fits) + split_to_fit(" ".join(words[middle:]), fits)


def pack_parts(parts, fits):
    result, current = [], ""
    for part in parts:
        for piece in split_to_fit(part, fits):
            candidate = current + "\n\n" + piece if current else piece
            if fits(candidate):
                current = candidate
            else:
                if current:
                    result.append(current)
                current = piece
    if current:
        result.append(current)
    return result


def chunk_document(text, fits):
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        raise ValueError("Document is empty.")
    return pack_parts(paragraphs, fits)
