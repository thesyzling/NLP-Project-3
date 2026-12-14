# Saved experiment runs

selected_runs.json points to the four final conditions: the complete article,
the prefix-truncated baseline, and two chunk sizes on the same 5,000-token part.
Each run directory contains its exact config, source/reference hashes, chunks,
raw Ollama request/response records, Map/Reduce outputs, final summary, model
metadata, status and ROUGE precision/recall/F1.

comparison.json includes those four conditions and the extra Map-only ablation.
map_only_summary.txt and map_only_metrics.json show what happens without Reduce.
key_fact_audit.json tracks selected facts at the beginning, middle and end.
hallucination_audit.json records one incorrect Map attribution that the final
Reduce summary omitted. rouge_comparison.png is the score chart.

Older preliminary runs remain in the local working folder but are not part of
the public submission package.
