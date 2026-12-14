# Document source and reference

- Paper: Nelson F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts.”
- Published in Transactions of the Association for Computational Linguistics, 12, 157–173 (2024).
- DOI: [10.1162/tacl_a_00638](https://doi.org/10.1162/tacl_a_00638)
- PDF: [ACL Anthology](https://aclanthology.org/2024.tacl-1.9.pdf)
- License: CC BY 4.0, as stated on the paper.
- Local file: lost_in_the_middle.pdf; extracted text: document.txt.
- Preparation: the author list, abstract, page headers, publication footers and bibliography are excluded from the summarization input. The complete narrative article and experimental appendices remain in the input. PDF text was extracted with pypdf; no OCR was needed.
- Reference: the paper’s own 145-word author-written abstract, extracted separately into reference.txt. It is never included in a model prompt.
- Direction: English research article → English summary.
- Model/data were not fine-tuned.
- Tokenizer only: Qwen/Qwen3-4B-Instruct-2507, Apache 2.0; source revision and checksums are in resources/source.json.

The document focuses on long-context information use, so it supports the required
discussion of Lost in the Middle. The ROUGE comparison is against the abstract,
not a claim of complete semantic or factual evaluation.
