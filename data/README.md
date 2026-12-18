# Project data

- lost_in_the_middle.pdf: 17-page open-access paper. Its CC BY 4.0 license is stated in the PDF.
- document.txt: extracted narrative and experimental appendices; abstract and bibliography excluded.
- reference.txt: 145-word author-written abstract, kept out of every model prompt.
- comparison_part.txt: fixed first 5,000 Qwen tokens used unchanged for both chunk-size runs.
- key_facts.json: facts selected from the beginning, middle and final appendix for the retention audit.
- SOURCE.md: authors, publication, source URL, license and extraction procedure.

Recreate document.txt and reference.txt with:

    python prepare_document.py

The extractor removes line breaks within each retained page. The 14 blank-line blocks track pages. A sentence can cross a page boundary. The notebook shows an example at the boundary of chunks 3 and 4.
