# Saved experiment runs

The four paths in selected_runs.json identify the runs used for the report. Each folder contains the source and reference hashes, chunks, model details, responses, scores and completion status. In the original baseline log, the prefix is stored separately in chunks.json. The prompt instructions are in experiment.py.

After the initial runs, the selected configuration snapshots were corrected to record the effective chunk targets (2,300, 1,500 and 900) and input paths. The baseline uses a prefix and has no chunk target. The recorded calls, summaries and scores are unchanged. The chunk lengths and hashes in inputs.json identify the actual data.

comparison.json includes the four runs and the joined Map text. Seconds sum the Ollama total_duration fields. map_only_summary.txt and map_only_metrics.json contain the alternative without Reduce. The notebook recalculates the comparison from the five Map outputs and the recorded Reduce response.

key_fact_audit.json locates three facts. hallucination_audit.json traces the loss of uncertainty from the paper to Map 5 and the final summary, plus the separate Map 1 error. These judgments describe the selected outputs. Revisit the passages if a new generation changes them.

The two live_chunk_ folders linked in Part 2 contain a later automatic run. Both final summaries and all three ROUGE scores match the corresponding report runs. Timings vary between runs. Running Part 2 creates fresh folders and leaves the original report selection intact.
