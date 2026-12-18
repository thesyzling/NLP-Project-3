"""Render the same three sections to Markdown and an A4 PDF."""
from pathlib import Path
from textwrap import wrap

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from nlp_common import read_json

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def content():
    rows = read_json(RESULTS / "comparison.json")
    full, base, large, small, joined = rows
    folder = ROOT / full["path"]
    cfg = read_json(folder / "config.json")
    model = read_json(folder / "model_info.json")
    maps = read_json(folder / "map_summaries.json")
    first = sum(len(m.split()) for m in maps)
    last = len((folder / "summary.txt").read_text(encoding="utf-8").split())
    settings = ", ".join(f"{k} {cfg[k]}" for k in
                         ("temperature", "seed", "top_k", "top_p", "min_p", "repeat_penalty"))
    names = ["Full Map-Reduce", "Beginning only", "Target 1,500", "Target 900", "Without Reduce"]
    table = [["Method", "Tokens", "Chunks", "R-1", "R-2", "R-L"]]
    for name, row in zip(names, rows):
        table.append([name, str(row["input_tokens"]), str(row["chunks"]),
                      *[f"{row[k]:.3f}" for k in ("rouge1", "rouge2", "rougeL")]])

    pages = [
        ("Long document summarization", [
            ("Research question", "How can a local model summarize a paper that exceeds its working context? We compared Map-Reduce with a single call on the beginning of the same paper."),
            ("Source and reference", "Liu et al., Lost in the Middle: How Language Models Use Long Contexts, TACL 12 (2024), pp. 157–173. We used pypdf 5.9.0 to extract the main text and experimental appendices. We excluded the bibliography and kept the authors’ 145-word abstract separate for evaluation. The model never received the abstract."),
            ("Token budget", "The bundled Qwen tokenizer counted 6,348 words as 9,175 tokens, 2.24 times the working context of 4,096. The model reports a maximum of 262,144. We configured a smaller context for the laptop GPU. Each prompt includes chat formatting. We reserve 384 tokens for Map or 512 for Reduce and the baseline, plus 128 safety tokens."),
            ("From pages to one summary", "Each of the 14 retained PDF page blocks can contain several paragraphs. We pack them in order up to 2,300 source tokens and split oversized blocks by sentence or word. Some page breaks interrupt sentences. Five Map calls extract facts. One Reduce call combines the five summaries and removes repetition. Larger inputs can require several Reduce levels."),
            ("Local inference", f"{model['model_tag']} · {model['details']['quantization_level']} · Ollama {model['ollama_version']}. Settings include {settings}, num_ctx {cfg['num_ctx']}, stream false and think false. No fine-tuning or cloud inference was used."),
            ("Reproduction", "Run SETUP.cmd once and open SUNUMU_AC.cmd. The notebook recomputes scores from local outputs. README.md lists the four inference commands. AI tools assisted with implementation and analysis.")
        ]),
        ("ROUGE and runtime", [
            ("Metric", "ROUGE-score 0.1.2 uses English stemming and the same author abstract for every row. F1 ranges from 0 to 1. R-1 compares words, R-2 compares adjacent word pairs and R-L uses the longest common subsequence."),
            ("Baseline", f"The prefix used {base['input_tokens']:,} tokens and took {base['seconds']:.2f} s versus {full['seconds']:.2f} s for the full pipeline. Shared wording between the introduction and abstract may favor the prefix. A higher overlap score cannot establish whole-paper coverage."),
            ("Chunk size", f"Both targets use the same first 5,000 tokens. The smaller target scored slightly higher with two extra Map calls. Total Ollama time rose from {large['seconds']:.2f} to {small['seconds']:.2f} s. The full-paper abstract provides only a partial reference for this passage."),
            ("Question 1 · Removing Reduce", f"Removing the model-call line leaves the five Map texts joined in order. Reduce compressed {first} words to {last}. ROUGE-1 rose from {joined['rouge1']:.3f} to {full['rouge1']:.3f} and ROUGE-L rose too. ROUGE-2 fell slightly.")
        ]),
        ("What survived compression?", [
            ("Lost in the Middle", "Models can miss evidence in the middle of a long input. We followed three facts from the source to their local summaries and then to the master summary. Keyword searches helped locate passages. We compared the meaning at each stage."),
            ("Beginning   /   lost in Map", "The introduction discusses quadratic attention cost and early context lengths of 512 to 2,048 tokens. Map 1 omits this point. It does not appear in the final summary."),
            ("Middle   /   retained", "The paper describes a drop of over 20% for GPT-3.5-Turbo and discusses 20- and 30-document settings. Map 2 and the final summary retain the drop. This is a finding from the source paper."),
            ("End   /   partly retained", "Map 5 includes the different positional biases of Llama-2 7B, 13B and 70B. The final summary mentions 13B and 70B but loses the contrast with 7B and the detailed comparison of fine-tuning effects."),
            ("Question 16 · A change in certainty", "The authors hypothesize that earlier work missed primacy bias because the models were small. Map 5 presents model size as a definite cause. Reduce repeats the claim. Separately, Map 1 mislabels the 56.1% closed-book score as a middle-position result. Reduce drops that number."),
            ("Limits", "Processing every block avoids losing the whole tail of the document. It cannot guarantee factual accuracy. A controlled position test would move the same fact across positions. One paper and one abstract cannot establish a general effect of chunk size."),
            ("Source", "ACL Anthology · https://aclanthology.org/2024.tacl-1.9/ · CC BY 4.0. The PDF, tokenizer provenance, model settings and recorded calls accompany the notebook.")
        ])
    ]
    return pages, table


def main():
    pages, table = content()
    md = ["# Project III · Technical report", ""]
    with PdfPages(ROOT / "REPORT.pdf") as pdf:
        for n, (title, sections) in enumerate(pages, 1):
            fig = plt.figure(figsize=(8.27, 11.69))
            ink, teal = "#162e48", "#006c69"
            def label(x, y, text, size=10, color=ink, weight="normal"):
                return fig.text(x, y, text, fontsize=size, color=color, weight=weight,
                                va="top", linespacing=1.36)
            label(.075, .95, "NLP    /    PROJECT III                                         LOCAL LANGUAGE MODELS", 9, teal, "bold")
            label(.075, .91, title, 21, ink, "bold")
            label(.075, .045, f"Project III     /     Qwen3 4B                                        {n}   of   {len(pages)}", 9, teal)
            md.extend(["## " + title, ""])
            y = .845
            for i, (heading, text) in enumerate(sections):
                md.extend(["### " + heading, "", text, ""])
                label(.075, y, heading, 11, teal, "bold")
                lines = wrap(text, width=88)
                label(.075, y-.026, "\n".join(lines))
                y -= .046 + .019 * len(lines)
                if n == 2 and i == 0:
                    md.extend(["| " + " | ".join(table[0]) + " |", "|---|---:|---:|---:|---:|---:|"])
                    for j, row in enumerate(table):
                        if j:
                            md.append("| " + " | ".join(row) + " |")
                        for x, value in zip([.075,.365,.49,.63,.74,.85], row):
                            label(x, y, value, 9.5, ink if j else teal, "normal" if j else "bold")
                        y -= .023
                    md.append("")
                    y -= .015
            if n == 2:
                md.extend(["![ROUGE comparison](results/rouge_comparison.png)", ""])
                ax = fig.add_axes([.08, .07, .84, y-.07])
                ax.imshow(plt.imread(RESULTS / "rouge_comparison.png"))
                ax.axis("off")
            fig.canvas.draw()
            if y < .06 or any(t.get_window_extent().x1 > fig.bbox.width*.96 for t in fig.texts):
                raise ValueError(f"Adjust report layout on page {n}")
            pdf.savefig(fig)
            plt.close(fig)
    (ROOT / "REPORT.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
