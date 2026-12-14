"""Build the comparison chart and start/middle/end evidence from saved outputs."""
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from metrics import rouge
from nlp_common import read_json, write_json

ROOT = Path(__file__).resolve().parent


def latest(label):
    paths = sorted(ROOT.joinpath("results").glob("*_" + label))
    paths = [path for path in paths if read_json(path / "status.json").get("status") == "complete"]
    if not paths:
        raise FileNotFoundError(f"No complete run for {label}.")
    return paths[-1]


def main():
    names = ["full_map_reduce", "truncated_baseline", "comparison_large_chunks", "comparison_small_chunks"]
    folders = {name: latest(name) for name in names}
    reference = (ROOT / "data/reference.txt").read_text(encoding="utf-8").strip()
    full = folders["full_map_reduce"]
    maps = read_json(full / "map_summaries.json")
    map_only = "\n\n".join(maps)
    map_only_scores = rouge(reference, map_only)
    (ROOT / "results/map_only_summary.txt").write_text(map_only + "\n", encoding="utf-8")
    write_json(ROOT / "results/map_only_metrics.json", map_only_scores)

    facts = read_json(ROOT / "data/key_facts.json")
    chunks = read_json(full / "chunks.json")
    chosen_chunks = {"beginning": 1, "middle": 2, "end": len(chunks)}
    evidence = []
    summary = (full / "summary.txt").read_text(encoding="utf-8").lower()
    for fact in facts:
        terms = [term.lower() for term in fact["search_terms"]]
        chunk_id = chosen_chunks[fact["position"]]
        selected_chunk = chunks[chunk_id - 1]["text"].lower()
        map_text = maps[chunk_id - 1].lower()
        map_matches = sum(term in map_text for term in terms)
        source_matches = [term for term in terms if term in selected_chunk]
        final_matches = [term for term in terms if term in summary]
        evidence.append({**fact, "selected_chunk": chunk_id, "selected_chunk_source_keyword_hits": source_matches,
                         "map_keyword_hits": map_matches, "final_keyword_hits": final_matches,
                         "human_assessment": "Review the source and summary side by side; keyword hits are a screening aid, not semantic proof."})
    write_json(ROOT / "results/key_fact_audit.json", evidence)
    hallucination = {
        "source_fact": "The article identifies 56.1% as the closed-book baseline and says some middle-position results fall below it.",
        "map_output_example": "GPT-3.5-Turbo performs at 56.1% when relevant info is in the middle, versus closed-book settings.",
        "where_introduced": "Map chunk 1",
        "final_summary_contains_56_1_percent": "56.1" in summary,
        "assessment": "The Map sentence misattributes the closed-book baseline. The final Reduce summary omits that number, so this specific error does not appear in the final summary.",
    }
    write_json(ROOT / "results/hallucination_audit.json", hallucination)

    rows = []
    for name, folder in folders.items():
        status = read_json(folder / "status.json")
        scores = read_json(folder / "metrics.json")
        input_info = read_json(folder / "inputs.json")
        rows.append({"name": name, "path": str(folder.relative_to(ROOT)).replace("\\", "/"),
                     "chunks": status.get("map_chunks", 1), "input_tokens": status.get("input_tokens", input_info["document_tokens"]),
                     **{metric: scores[metric]["f1"] for metric in ("rouge1", "rouge2", "rougeL")}})
    rows.append({"name": "map_only_no_reduce", "path": "results/map_only_summary.txt",
                 "chunks": len(maps), **{metric: map_only_scores[metric]["f1"] for metric in ("rouge1", "rouge2", "rougeL")}})
    write_json(ROOT / "results/comparison.json", rows)
    (ROOT / "results/selected_runs.json").write_text(json.dumps({name: str(path.relative_to(ROOT)).replace("\\", "/")
        for name, path in folders.items()}, indent=2) + "\n", encoding="utf-8")

    labels = ["Map-Reduce\nfull paper", "Truncated\nbeginning", "Larger\nchunks (1500)", "Smaller\nchunks (900)", "Map only\n(no Reduce)"]
    series = rows
    x = list(range(len(labels)))
    width = .23
    fig, ax = plt.subplots(figsize=(10, 5))
    for offset, metric, caption in [(-width, "rouge1", "ROUGE-1"), (0, "rouge2", "ROUGE-2"), (width, "rougeL", "ROUGE-L")]:
        values = [row[metric] for row in series]
        ax.bar([i + offset for i in x], values, width, label=caption)
    ax.set_xticks(x, labels)
    ax.set_ylabel("F1 (0–1)")
    ax.set_ylim(0, 1)
    ax.set_title("ROUGE against the paper’s author-written abstract")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(ROOT / "results/rouge_comparison.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"runs": rows, "key_fact_audit": evidence}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
