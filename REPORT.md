# Project III · Technical report

## Long document summarization

### Research question

How can a local model summarize a paper that exceeds its working context? We compared Map-Reduce with a single call on the beginning of the same paper.

### Source and reference

Liu et al., Lost in the Middle: How Language Models Use Long Contexts, TACL 12 (2024), pp. 157–173. We used pypdf 5.9.0 to extract the main text and experimental appendices. We excluded the bibliography and kept the authors’ 145-word abstract separate for evaluation. The model never received the abstract.

### Token budget

The bundled Qwen tokenizer counted 6,348 words as 9,175 tokens, 2.24 times the working context of 4,096. The model reports a maximum of 262,144. We configured a smaller context for the laptop GPU. Each prompt includes chat formatting. We reserve 384 tokens for Map or 512 for Reduce and the baseline, plus 128 safety tokens.

### From pages to one summary

Each of the 14 retained PDF page blocks can contain several paragraphs. We pack them in order up to 2,300 source tokens and split oversized blocks by sentence or word. Some page breaks interrupt sentences. Five Map calls extract facts. One Reduce call combines the five summaries and removes repetition. Larger inputs can require several Reduce levels.

### Local inference

qwen3:4b-instruct · Q4_K_M · Ollama 0.18.3. Settings include temperature 0.1, seed 42, top_k 20, top_p 0.8, min_p 0.0, repeat_penalty 1.0, num_ctx 4096, stream false and think false. No fine-tuning or cloud inference was used.

### Reproduction

Run SETUP.cmd once and open SUNUMU_AC.cmd. The notebook recomputes scores from local outputs. README.md lists the four inference commands. AI tools assisted with implementation and analysis.

## ROUGE and runtime

### Metric

ROUGE-score 0.1.2 uses English stemming and the same author abstract for every row. F1 ranges from 0 to 1. R-1 compares words, R-2 compares adjacent word pairs and R-L uses the longest common subsequence.

| Method | Tokens | Chunks | R-1 | R-2 | R-L |
|---|---:|---:|---:|---:|---:|
| Full Map-Reduce | 9175 | 5 | 0.293 | 0.087 | 0.155 |
| Beginning only | 3391 | 1 | 0.567 | 0.255 | 0.340 |
| Target 1,500 | 5000 | 5 | 0.335 | 0.107 | 0.176 |
| Target 900 | 5000 | 7 | 0.383 | 0.128 | 0.180 |
| Without Reduce | 9175 | 5 | 0.216 | 0.091 | 0.117 |

### Baseline

The prefix used 3,391 tokens and took 3.91 s versus 25.77 s for the full pipeline. Shared wording between the introduction and abstract may favor the prefix. A higher overlap score cannot establish whole-paper coverage.

### Chunk size

Both targets use the same first 5,000 tokens. The smaller target scored slightly higher with two extra Map calls. Total Ollama time rose from 16.95 to 22.48 s. The full-paper abstract provides only a partial reference for this passage.

### Question 1 · Removing Reduce

Removing the model-call line leaves the five Map texts joined in order. Reduce compressed 679 words to 163. ROUGE-1 rose from 0.216 to 0.293 and ROUGE-L rose too. ROUGE-2 fell slightly.

![ROUGE comparison](results/rouge_comparison.png)

## What survived compression?

### Lost in the Middle

Models can miss evidence in the middle of a long input. We followed three facts from the source to their local summaries and then to the master summary. Keyword searches helped locate passages. We compared the meaning at each stage.

### Beginning   /   lost in Map

The introduction discusses quadratic attention cost and early context lengths of 512 to 2,048 tokens. Map 1 omits this point. It does not appear in the final summary.

### Middle   /   retained

The paper describes a drop of over 20% for GPT-3.5-Turbo and discusses 20- and 30-document settings. Map 2 and the final summary retain the drop. This is a finding from the source paper.

### End   /   partly retained

Map 5 includes the different positional biases of Llama-2 7B, 13B and 70B. The final summary mentions 13B and 70B but loses the contrast with 7B and the detailed comparison of fine-tuning effects.

### Question 16 · A change in certainty

The authors hypothesize that earlier work missed primacy bias because the models were small. Map 5 presents model size as a definite cause. Reduce repeats the claim. Separately, Map 1 mislabels the 56.1% closed-book score as a middle-position result. Reduce drops that number.

### Limits

Processing every block avoids losing the whole tail of the document. It cannot guarantee factual accuracy. A controlled position test would move the same fact across positions. One paper and one abstract cannot establish a general effect of chunk size.

### Source

ACL Anthology · https://aclanthology.org/2024.tacl-1.9/ · CC BY 4.0. The PDF, tokenizer provenance, model settings and recorded calls accompany the notebook.
