# Project III — Technical Report

## Document and method

The experiment summarizes Nelson F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” TACL 12 (2024), pages 157–173. The input is the paper narrative and experimental appendices; the abstract and bibliography are excluded. The 145-word author-written abstract is the human reference and is never sent to Ollama. PDF extraction used pypdf 5.9.0. The source is CC BY 4.0; see data/SOURCE.md.

The full text contains 6,348 words and 9,175 tokens under the bundled Qwen tokenizer. This is 2.24 times the 4,096-token working context. The model reports a maximum context of 262,144; the experiment uses 4,096 to fit local GPU memory. Paragraphs are packed up to 2,300 content tokens and split at sentence/word boundaries when needed. Map outputs are capped at 384 tokens; Reduce outputs at 512, with a 128-token safety reserve. Five Map chunks feed one Reduce call.

Model: qwen3:4b-instruct, Q4_K_M, 4-bit, 4.0B parameters; Ollama 0.18.3. Temperature 0.1, seed 42, top_k 20, top_p 0.8, min_p 0, repeat_penalty 1.0, num_ctx 4096, stream=false, think=false. Map/Reduce use different instructions. No fine-tuning or cloud API was used.

## ROUGE results

ROUGE-score 0.1.2 uses English stemming and one reference. Scores are F1 on a 0–1 scale.

| Run | Input tokens | Chunks | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| full_map_reduce | 9175 | 5 | 0.293 | 0.087 | 0.155 |
| truncated_baseline | 3391 | 1 | 0.567 | 0.255 | 0.340 |
| comparison_large_chunks | 5000 | 5 | 0.335 | 0.107 | 0.176 |
| comparison_small_chunks | 5000 | 7 | 0.383 | 0.128 | 0.180 |

The truncated beginning baseline scores higher than full Map-Reduce (ROUGE-1 0.567 vs. 0.293). This is largely because the reference is the article abstract and the beginning repeats its framing and wording. Lexical overlap does not show that the baseline covers more of the whole paper.

The same 5,000-token prefix was tested with 1,500-token targets (5 chunks) and 900-token targets (7 chunks). The smaller chunks score somewhat higher across the three metrics, while requiring two more Map calls. This is a single comparison on one document and one reference.

## Lost in the Middle and factual checks

| Position | Selected source fact | Map stage | Final summary |
|---|---|---|---|
| Beginning | Transformer attention cost grows quadratically with sequence length; early context windows were commonly 512–2048 tokens. | The introduction says attention cost grows quadratically and cites 512–2,048-token contexts. This detail is absent from Map 1 and the final summary. |
| Middle | GPT-3.5-Turbo performance falls over 20 percentage points when the relevant passage is placed in the middle in 20- and 30-document conditions. | The experiment reports a >20% drop in 20/30-document settings. Map 2 and the final summary retain this point. |
| End | Llama-2 7B shows recency bias; 13B and 70B show primacy and recency bias. Fine-tuning reduces the 13B worst-case disparity but has little effect on 70B. | Appendix E compares Llama-2 7B/13B/70B positional bias and fine-tuning. Map 5 retains the scale details; the final summary omits them. |

Map-Reduce prevents the entire source from being cut to one context window, but it does not ensure every fact survives successive compression. The central middle-position finding remains, while a beginning detail is lost during Map and final-appendix details are lost during Reduce. This positional content audit is not a controlled measurement of Qwen’s own Lost in the Middle bias.

One Map output incorrectly assigns the paper’s 56.1% closed-book baseline to a middle-position result. The master summary omits this figure. The error appears in Map, not in the final summary. ROUGE alone would not identify this mistake.

## Limits and reproduction

The paper’s abstract is a concise reference, not a complete summary of every appendix. ROUGE is a surface-overlap measure, and one reference can favor wording near the beginning. The fact audit is manual; keyword hits are only a screening aid. No statistical significance or general model-quality claim is made.

Run SETUP.cmd, open the notebook with SUNUMU_AC.cmd, then use the saved results. To reproduce inference, run the four commands in README.md from this folder. Each run saves prompts, raw responses, token counts, parameters and metrics under results/.

Sources: https://aclanthology.org/2024.tacl-1.9/ ; https://docs.ollama.com/api/chat ; https://github.com/google-research/google-research/tree/master/rouge

AI tools assisted with coding and qualitative analysis. No model training or cloud inference was performed.
