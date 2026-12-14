"""English ROUGE-1/2/L against an external human reference; no inference."""
from pathlib import Path
from importlib.metadata import version

from nlp_common import read_json, write_json


def rouge(reference, prediction):
    """Return ROUGE-1/2/L precision, recall and F1 on the 0..1 scale."""
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference.strip(), prediction.strip())
    return {key: {"precision": value.precision, "recall": value.recall, "f1": value.fmeasure}
            for key, value in scores.items()}


def evaluate(folder):
    folder = Path(folder)
    if read_json(folder / "status.json")["status"] != "complete":
        raise ValueError("Cannot score an incomplete summarization run.")
    if read_json(folder / "config.json")["language"].lower() not in {"english", "en"}:
        raise ValueError("Default ROUGE tokenizer/stemmer is configured for English; adapt it before changing language.")
    reference = (folder / "reference.txt").read_text(encoding="utf-8").strip()
    prediction = (folder / "summary.txt").read_text(encoding="utf-8").strip()
    if not reference or not prediction:
        raise ValueError("Summary and reference must be nonempty.")
    write_json(folder / "metrics.json", {"rouge_score_version": version("rouge-score"),
        "language": "English", "use_stemmer": True, "scale": "0..1",
        "scores": rouge(reference, prediction)})
    print(f"ROUGE metrics saved: {folder / 'metrics.json'}")
