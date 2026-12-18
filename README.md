# Project III — Long-Document Summarization

Summarize the full 9,175-token research article with a local Ollama model. The experiment uses Map-Reduce over extracted PDF page blocks at a 4,096-token context limit, compares it with a truncated-beginning baseline, and tests two chunk sizes on the same 5,000-token part.

[Presentation notebook](Project_3.ipynb) · [Technical report (PDF)](REPORT.pdf)

## Recorded demonstration

The live tests start at 08:03 and the defense starts at 12:29. Both live runs used the same first 5,000 tokens. The reported F1 scores and final summaries match the earlier comparison. Ollama processing times vary across runs.

| Run from the video | Map calls | ROUGE-1 | ROUGE-2 | ROUGE-L | Ollama time |
|---|---:|---:|---:|---:|---:|
| [1,500 tokens](results/20261218T211348_131648Z_live_chunk_1500/) | 5 | 0.335 | 0.107 | 0.176 | 22.14 s |
| [900 tokens](results/20261218T211411_254631Z_live_chunk_900/) | 7 | 0.383 | 0.128 | 0.180 | 24.30 s |

The notebook includes outputs from a separate run. Each execution of Part 2 generates fresh results.

## Open the presentation notebook

1. Double-click SETUP.cmd once. It creates this folder’s Python environment and installs the pinned packages. It does not download model weights.
2. Double-click SUNUMU_AC.cmd. The English Project_3.ipynb notebook opens.
3. In Part 2, press **Shift + Enter once**. This cell can also run on its own. It connects to the local Ollama service or starts it automatically, checks the installed model and runs both chunk sizes in sequence. **Run All** also triggers real local inference. To view existing outputs, just open the notebook.
4. Keep the recording continuous through both summaries and the final chart. Each Map output appears as it finishes. The table, chart and result links use only the two new runs. Each execution saves new timestamped folders under `results/`. Parts 1 and 3 use the recorded full-paper experiment.

Install Ollama and the local `qwen3:4b-instruct` model (Q4_K_M) before the live demonstration. The notebook makes no downloads. If startup fails, check `.runtime/ollama.log`. If the model check fails, check `ollama list` before recording.

## Run from a terminal

From this folder, with the environment created:

    .\.venv\Scripts\python.exe experiment.py preview
    .\.venv\Scripts\python.exe experiment.py map-reduce --execute --label full_map_reduce
    .\.venv\Scripts\python.exe experiment.py baseline --execute --label truncated_baseline
    .\.venv\Scripts\python.exe experiment.py map-reduce --execute --document data\comparison_part.txt --chunk-tokens 1500 --label comparison_large_chunks
    .\.venv\Scripts\python.exe experiment.py map-reduce --execute --document data\comparison_part.txt --chunk-tokens 900 --label comparison_small_chunks
    .\.venv\Scripts\python.exe analyze_results.py
    .\.venv\Scripts\python.exe report.py

The first command is a CPU-only preview. Each inference command saves a new timestamped folder under results. The run directory contains the chunks, responses and generation options. The original baseline input is in chunks.json. Instructions are defined in experiment.py. Use status.json for execution status.

## Source and reference

The input is the complete narrative article and experimental appendices of Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” published in TACL (2024). The bibliography and author abstract are excluded from the input. The reference is the paper’s own 145-word author-written abstract and is never sent to the model. The paper states a CC BY 4.0 license. Source details and extraction notes are in data/SOURCE.md.

The PDF was extracted with pypdf. The exact tokenizer files are from Qwen/Qwen3-4B-Instruct-2507 (Apache 2.0); their source revision and file hashes are in resources/source.json. The full text is 6,348 words and 9,175 Qwen tokens. It is 2.24 times the 4,096-token experiment context. The model card reports 262,144 as its maximum context; 4,096 is the tested working limit chosen for the laptop GPU.

## Method and settings

The extractor joins lines within each retained PDF page. The chunker packs the 14 resulting blocks in order, then splits oversized blocks by sentence or word. Some sentences cross page boundaries and can be split between chunks. The local tokenizer counts each source chunk and the full Ollama chat template. Map input is limited to 2,300 content tokens, with 384 output tokens and a 128-token safety margin. Ordered Map summaries are packed into groups that fit the same 4,096-token context, then reduced until one master summary remains. Temperature is 0.1 and seed is 42. The same settings apply to baseline and chunk-size tests; the latter use targets of 1,500 and 900 content tokens.

Model: qwen3:4b-instruct, Q4_K_M, 4-bit, 4.0B parameters. Ollama 0.18.3. Fixed options: temperature 0.1, seed 42, top_k 20, top_p 0.8, min_p 0, repeat_penalty 1.0, num_ctx 4096, stream false, think false. Map output cap 384 and Reduce/baseline cap 512. The model’s reported maximum context is 262,144. No fine-tuning was performed.

ROUGE-1, ROUGE-2 and ROUGE-L use rouge-score 0.1.2, English stemming, one human reference and a 0–1 scale. Precision, recall and F1 are retained in each result. ROUGE measures lexical overlap; it cannot establish factual correctness or summary completeness by itself.

## Results

| Run | Chunks | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
|---|---:|---:|---:|---:|
| Full article, Map-Reduce | 5 | 0.293 | 0.087 | 0.155 |
| Truncated beginning baseline | 1 | 0.567 | 0.255 | 0.340 |
| Same 5,000-token part, 1,500-token chunks | 5 | 0.335 | 0.107 | 0.176 |
| Same 5,000-token part, 900-token chunks | 7 | 0.383 | 0.128 | 0.180 |

The higher truncated-baseline score is not evidence that the baseline covers more of the article: its beginning overlaps strongly with the abstract reference. Smaller chunks modestly improve overlap on this single 5,000-token part, at the cost of two extra Map calls. One document and one reference do not support broad conclusions.

The beginning/middle/end audit shows that the middle-position finding was retained, while the introduction’s attention-cost detail was omitted and the final Llama-2 comparison was partly retained. The pipeline addresses the input-window limit by processing every chunk, but the Reduce step can still discard details. This audit does not claim a controlled test of positional bias in Qwen.

Map 5 converts a hypothesis about small models into a definite cause. The final summary keeps that overstatement. Another error, the incorrect attribution of a 56.1% score in Map 1, disappears during reduction. The defense section displays the source and both stages.

## Files

- Project_3.ipynb — English walkthrough, saved results, live chunk comparison and defense answers.
- experiment.py — token-aware Map-Reduce, baseline and adjustable chunk-size runs.
- chunking.py / nlp_common.py — block packing, local tokenizer budget and localhost-only Ollama calls.
- metrics.py / analyze_results.py — ROUGE and evidence/comparison chart.
- prepare_document.py — reproducible PDF text/reference extraction.
- report.py / REPORT.pdf / REPORT.md — three-page technical report and source form.
- data/ — source PDF, extracted full text, reference abstract, fixed live-test segment and source notes.
- results/ — saved raw calls, Map/Reduce outputs, scores and figures.

The results folder contains the four report conditions and the two pairs of live runs from the notebook and video. AI tools assisted with implementation and result analysis.
