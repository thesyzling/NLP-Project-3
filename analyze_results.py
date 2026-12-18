"""Show live results and build the report from recorded experiments."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from metrics import rouge
from nlp_common import read_json, write_json

ROOT = Path(__file__).resolve().parent


def comparison_figure(table, mode):
    """Use only the two runs shown in the notebook."""
    scores = table.set_index("Method")[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].T
    ax = scores.plot.bar(figsize=(8, 3.5), color=["#285A88", "#078171"], rot=0, width=.68)
    ax.set_title(f"{mode}   /   Same passage, two chunk sizes", loc="left", pad=14)
    ax.set_ylabel("ROUGE F1")
    ax.set_ylim(0, max(.1, scores.max().max() * 1.32))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title=None, frameon=False, ncols=2, loc="upper right")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)
    fig = ax.figure
    fig.tight_layout()
    plt.close(fig)
    return fig


def show_live_results(folders):
    """Only display scores and links for the two runs that just finished."""
    import pandas as pd
    from IPython.display import Markdown, display

    rows, links = [], []
    for folder in folders:
        size = read_json(folder / "config.json")["chunk_tokens"]
        status = read_json(folder / "status.json")
        metrics = read_json(folder / "metrics.json")
        summary = (folder / "summary.txt").read_text(encoding="utf-8")
        calls = (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        seconds = sum(json.loads(line)["response"]["total_duration"] for line in calls) / 1e9
        rows.append({"Method": f"{size} tokens", "Words": len(summary.split()),
                     "ROUGE-1": metrics["rouge1"]["f1"], "ROUGE-2": metrics["rouge2"]["f1"],
                     "ROUGE-L": metrics["rougeL"]["f1"], "Chunks": status["map_chunks"],
                     "Seconds": round(seconds, 2)})
        path = folder.relative_to(ROOT).as_posix()
        links.append(f"**{size} tokens** · [Map outputs]({path}/map_summaries.json) · "
                     f"[Final summary]({path}/summary.txt) · [ROUGE]({path}/metrics.json)")
    table = pd.DataFrame(rows)
    display(Markdown("### LIVE RESULTS"))
    display(table.round(3))
    display(comparison_figure(table, "LIVE"))
    display(Markdown("\n\n".join(links)))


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

    evidence = []
    summary = (full / "summary.txt").read_text(encoding="utf-8").lower()
    for fact in facts:
        terms = [term.lower() for term in fact["search_terms"]]
        chunk_id = next(c["id"] for c in chunks if fact["anchor"] in c["text"])
        selected_chunk = chunks[chunk_id - 1]["text"].lower()
        map_text = maps[chunk_id - 1].lower()
        map_matches = sum(term in map_text for term in terms)
        source_matches = [term for term in terms if term in selected_chunk]
        final_matches = [term for term in terms if term in summary]
        evidence.append({**fact, "selected_chunk": chunk_id, "selected_chunk_source_keyword_hits": source_matches,
                         "map_keyword_hits": map_matches, "final_keyword_hits": final_matches,
                         "human_assessment": "Review the source and summary side by side; keyword hits are a screening aid, not semantic proof."})
    write_json(ROOT / "results/key_fact_audit.json", evidence)
    def sentence(text, start):
        if start not in text:
            return None
        return text[text.index(start):].split(". ", 1)[0].rstrip(".") + "."

    original = sentence(chunks[-1]["text"], "Given these results, we hypothesize")
    map_claim = sentence(maps[-1], "Prior work missed primacy bias")
    final_claim = sentence((full / "summary.txt").read_text(encoding="utf-8"), "Prior work missed primacy bias")
    hallucination = {
        "source_excerpt": original, "map_excerpt": map_claim, "final_excerpt": final_claim,
        "certainty_check": ("The authors propose a hypothesis. Map 5 states it as a cause and Reduce keeps that stronger claim."
                            if original and map_claim and final_claim else "Review this run manually. Wording changed."),
        "source_fact": "The article identifies 56.1% as the closed-book baseline and says some middle-position results fall below it.",
        "map_output_example": sentence(maps[0], "GPT-3.5-Turbo performs at 56.1%"),
        "where_introduced": "Map chunk 1",
        "final_summary_contains_56_1_percent": "56.1" in summary,
        "assessment": "The Map sentence misattributes the closed-book baseline. The final Reduce summary omits that number, so this specific error does not appear in the final summary.",
    }
    write_json(ROOT / "results/hallucination_audit.json", hallucination)

    rows = []
    for name, folder in folders.items():
        status = read_json(folder / "status.json")
        scores = rouge(reference, (folder / "summary.txt").read_text(encoding="utf-8"))
        calls = [json.loads(line) for line in (folder / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
        input_info = read_json(folder / "inputs.json")
        rows.append({"name": name, "path": str(folder.relative_to(ROOT)).replace("\\", "/"),
                     "target": read_json(folder / "config.json")["chunk_tokens"],
                     "seconds": round(sum(c["response"]["total_duration"] for c in calls) / 1e9, 2),
                     "chunks": status.get("map_chunks", 1), "input_tokens": status.get("input_tokens", input_info["document_tokens"]),
                     **{metric: scores[metric]["f1"] for metric in ("rouge1", "rouge2", "rougeL")}})
    rows.append({"name": "map_only_no_reduce", "path": "results/map_only_summary.txt",
                 "input_tokens": rows[0]["input_tokens"], "chunks": len(maps), **{metric: map_only_scores[metric]["f1"] for metric in ("rouge1", "rouge2", "rougeL")}})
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
