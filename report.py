"""Build the short technical report from the saved, named experiment runs."""
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from nlp_common import read_json

ROOT = Path(__file__).resolve().parent


def read_runs():
    selected = read_json(ROOT / "results/selected_runs.json")
    return {name: ROOT / path for name, path in selected.items()}


def run_metrics(folder):
    return read_json(folder / "metrics.json")


def write_markdown(runs, rows, audit, hallucination):
    source = read_json(ROOT / "data/SOURCE.md") if False else None
    del source
    lines = [
        "# Project III — Technical Report",
        "",
        "## Document and method",
        "",
        "The experiment summarizes Nelson F. Liu et al., “Lost in the Middle: How Language Models Use Long Contexts,” TACL 12 (2024), pages 157–173. The input is the paper narrative and experimental appendices; the abstract and bibliography are excluded. The 145-word author-written abstract is the human reference and is never sent to Ollama. PDF extraction used pypdf 5.9.0. The source is CC BY 4.0; see data/SOURCE.md.",
        "",
        "The full text contains 6,348 words and 9,175 tokens under the bundled Qwen tokenizer. This is 2.24 times the 4,096-token working context. The model reports a maximum context of 262,144; the experiment uses 4,096 to fit local GPU memory. Paragraphs are packed up to 2,300 content tokens and split at sentence/word boundaries when needed. Map outputs are capped at 384 tokens; Reduce outputs at 512, with a 128-token safety reserve. Five Map chunks feed one Reduce call.",
        "",
        "Model: qwen3:4b-instruct, Q4_K_M, 4-bit, 4.0B parameters; Ollama 0.18.3. Temperature 0.1, seed 42, top_k 20, top_p 0.8, min_p 0, repeat_penalty 1.0, num_ctx 4096, stream=false, think=false. Map/Reduce use different instructions. No fine-tuning or cloud API was used.",
        "",
        "## ROUGE results",
        "",
        "ROUGE-score 0.1.2 uses English stemming and one reference. Scores are F1 on a 0–1 scale.",
        "",
        "| Run | Input tokens | Chunks | ROUGE-1 | ROUGE-2 | ROUGE-L |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['name']} | {row.get('input_tokens','—')} | {row['chunks']} | {row['rouge1']:.3f} | {row['rouge2']:.3f} | {row['rougeL']:.3f} |")
    lines += [
        "",
        f"The truncated beginning baseline scores higher than full Map-Reduce (ROUGE-1 {rows[1]['rouge1']:.3f} vs. {rows[0]['rouge1']:.3f}). This is largely because the reference is the article abstract and the beginning repeats its framing and wording. Lexical overlap does not show that the baseline covers more of the whole paper.",
        "",
        "The same 5,000-token prefix was tested with 1,500-token targets (5 chunks) and 900-token targets (7 chunks). The smaller chunks score somewhat higher across the three metrics, while requiring two more Map calls. This is a single comparison on one document and one reference.",
        "",
        "## Lost in the Middle and factual checks",
        "",
        "| Position | Selected source fact | Map stage | Final summary |",
        "|---|---|---|---|",
    ]
    stage_notes = {
        "beginning": "The introduction says attention cost grows quadratically and cites 512–2,048-token contexts. This detail is absent from Map 1 and the final summary.",
        "middle": "The experiment reports a >20% drop in 20/30-document settings. Map 2 and the final summary retain this point.",
        "end": "Appendix E compares Llama-2 7B/13B/70B positional bias and fine-tuning. Map 5 retains the scale details; the final summary omits them.",
    }
    for item in audit:
        lines.append(f"| {item['position'].title()} | {item['expected_fact']} | {stage_notes[item['position']]} |")
    lines += [
        "",
        "Map-Reduce prevents the entire source from being cut to one context window, but it does not ensure every fact survives successive compression. The central middle-position finding remains, while a beginning detail is lost during Map and final-appendix details are lost during Reduce. This positional content audit is not a controlled measurement of Qwen’s own Lost in the Middle bias.",
        "",
        f"One Map output incorrectly assigns the paper’s 56.1% closed-book baseline to a middle-position result. The master summary omits this figure. The error appears in Map, not in the final summary. ROUGE alone would not identify this mistake.",
        "",
        "## Limits and reproduction",
        "",
        "The paper’s abstract is a concise reference, not a complete summary of every appendix. ROUGE is a surface-overlap measure, and one reference can favor wording near the beginning. The fact audit is manual; keyword hits are only a screening aid. No statistical significance or general model-quality claim is made.",
        "",
        "Run SETUP.cmd, open the notebook with SUNUMU_AC.cmd, then use the saved results. To reproduce inference, run the four commands in README.md from this folder. Each run saves prompts, raw responses, token counts, parameters and metrics under results/.",
        "",
        "Sources: https://aclanthology.org/2024.tacl-1.9/ ; https://docs.ollama.com/api/chat ; https://github.com/google-research/google-research/tree/master/rouge",
        "",
        "AI tools assisted with coding and qualitative analysis. No model training or cloud inference was performed.",
    ]
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_pdf(rows, audit, hallucination):
    runs = read_runs()
    def page(pdf, title, paragraphs, table=None, chart=False):
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.07, .955, title, fontsize=16, weight="bold")
        y = .915
        for paragraph in paragraphs:
            wrapped = textwrap.wrap(paragraph, 105, break_long_words=False)
            fig.text(.07, y, "\n".join(wrapped), fontsize=9, va="top", linespacing=1.35)
            y -= len(wrapped) * .017 + .023
        if table:
            ax = fig.add_axes([.07, y - .22, .86, .18])
            ax.axis("off")
            tbl = ax.table(cellText=table[1], colLabels=table[0], loc="center", cellLoc="left")
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1, 1.45)
            y -= .26
        if chart:
            image = plt.imread(ROOT / "results/rouge_comparison.png")
            ax = fig.add_axes([.06, .08, .88, .34])
            ax.imshow(image)
            ax.axis("off")
        fig.text(.07, .035, "NLP Project III · Qwen3 local Map-Reduce", fontsize=8, color="#555555")
        if y < .08 and not chart:
            plt.close(fig)
            raise ValueError(f"Report page overflows: {title}")
        pdf.savefig(fig)
        plt.close(fig)

    model_info = read_json(runs["full_map_reduce"] / "model_info.json")
    vram = model_info.get("loaded_runtime", {}).get("size_vram")
    vram_gb = f"{vram / 1_000_000_000:.2f} GB VRAM" if vram else "GPU residency recorded in the run metadata"
    with PdfPages(ROOT / "REPORT.pdf") as pdf:
        page(pdf, "Project III — Method",
             ["Task: summarize the entire research article locally with a 4,096-token context, then compare it with its human-written abstract using ROUGE.",
              "Source: Liu et al., Lost in the Middle: How Language Models Use Long Contexts, TACL 12 (2024). The input includes the narrative and experimental appendices; it excludes the author abstract and bibliography. The 145-word author abstract is the reference and is never in a prompt. PDF text was extracted with pypdf 5.9.0. The paper states CC BY 4.0.",
              "The source has 6,348 words and 9,175 Qwen tokens, 2.24× the working context. Paragraphs are packed at a 2,300-token content target; overlong paragraphs split on sentence and word boundaries. The local tokenizer counts the rendered chat template. Five Map calls each reserve 384 output tokens. One Reduce call uses the ordered Map summaries and a 512-token output cap. A 128-token safety reserve is kept.",
              f"Model: {model_info['model_tag']} · {model_info['details']['quantization_level']} · {model_info['details']['parameter_size']}. Ollama {model_info['ollama_version']}; Ollama reports {vram_gb} loaded for this run. Maximum context reported by the model: 262,144; experiment context: 4,096. Options: temperature .1, seed 42, top_k 20, top_p .8, min_p 0, repeat_penalty 1.0. No training or cloud API." ])
        table_rows = [[r["name"].replace("_", " "), str(r.get("input_tokens", "—")), str(r["chunks"]),
                       f"{r['rouge1']:.3f}", f"{r['rouge2']:.3f}", f"{r['rougeL']:.3f}"] for r in rows]
        page(pdf, "Results and Chunk Size",
             ["ROUGE-score 0.1.2 with English stemming; one author-written reference; report F1 on a 0–1 scale. The figure compares full Map-Reduce, a prefix-truncated baseline, two chunk sizes on the same 5,000-token prefix, and concatenated Map outputs without Reduce."],
             table=(["Run", "Input tokens", "Chunks", "R-1", "R-2", "R-L"], table_rows), chart=True)
        stage_notes = [
            "Beginning: the introduction says attention cost grows quadratically and cites early 512–2,048-token contexts. The map and final summaries omit this detail.",
            "Middle: the paper reports a >20% performance drop in 20/30-document settings when relevant information is in the middle. Map 2 and the master summary retain it.",
            "End: Appendix E compares Llama-2 7B, 13B and 70B positional bias. Map 5 keeps this detail; the final summary does not.",
        ]
        page(pdf, "Information Retention",
             ["The pipeline lets the model process every chunk within its working context, but Map-Reduce can still lose facts while compressing. The beginning/middle/end review is a content audit, not a controlled positional-bias experiment."],
             table=(["Position", "Finding"], [[x["position"].title(), stage_notes[i]] for i, x in enumerate(audit)]))
        page(pdf, "Interpretation and Limits",
             [f"The prefix-truncated baseline scores higher than full Map-Reduce (ROUGE-1 {rows[1]['rouge1']:.3f} vs. {rows[0]['rouge1']:.3f}). Its wording overlaps with the abstract reference, so a higher score does not prove more complete coverage.",
              f"The 5,000-token comparison uses 1,500-token chunks (5 chunks) and 900-token chunks (7 chunks). Smaller chunks improve these three ROUGE F1 values slightly but require two extra Map calls. This is one document and one reference.",
              hallucination["map_output_example"] + " The paper identifies 56.1% as the closed-book baseline, and says some middle-position scores are lower. The final summary omits the number; this error occurs in Map, not Reduce.",
              "ROUGE rewards word overlap and cannot verify facts. The abstract does not cover every appendix, and a single reference may favor the introduction. The fact audit was read against the source; it is not an automatic factuality score.",
              "Reproduction: run SETUP.cmd, open SUNUMU_AC.cmd, or follow README.md. Each run saves its input, prompts, raw responses, token budgets, model metadata and scores. Sources: ACL Anthology 2024.tacl-1.9; Ollama chat API; Google rouge-score. AI tools assisted with coding and analysis."])


def main():
    runs = read_runs()
    names = ["full_map_reduce", "truncated_baseline", "comparison_large_chunks", "comparison_small_chunks"]
    rows = read_json(ROOT / "results/comparison.json")
    # Exclude the diagnostic Map-only row from the four-condition table in the report.
    rows = [next(row for row in rows if row["name"] == name) for name in names]
    audit = read_json(ROOT / "results/key_fact_audit.json")
    hallucination = read_json(ROOT / "results/hallucination_audit.json")
    write_markdown(runs, rows, audit, hallucination)
    make_pdf(rows, audit, hallucination)
    print("Saved REPORT.md and REPORT.pdf.")


if __name__ == "__main__":
    main()
