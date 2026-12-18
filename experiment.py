"""Local-only Map-Reduce, truncated baseline and chunk-size comparison."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from chunking import chunk_document, pack_parts
from metrics import rouge
from nlp_common import ContextBudget, LocalOllama, read_json, write_json
ROOT = Path(__file__).resolve().parent

def prompt(text, phase, language="English"):
    if phase == "map":
        instruction = ("Summarize this document segment in no more than 130 words. Keep names, "
                       "numbers, dates, findings, limitations and causal relationships. Do not add facts.")
    elif phase == "reduce":
        instruction = ("Combine these ordered segment summaries into one coherent summary of no more "
                       "than 190 words. Preserve important facts, numbers, findings and caveats. Remove repetition.")
    else:
        instruction = ("Summarize the supplied beginning of a longer research article in no more than "
                       "190 words. State that it is based only on the available beginning. Do not add facts.")
    return [{"role": "system", "content": instruction + f" Write in {language}. Use only the supplied text. Return only the summary."},
            {"role": "user", "content": text}]

def tokenizer_and_budget(config):
    budget = ContextBudget(ROOT, config)
    return budget, budget.tokenizer

def split_for(text, budget, config, chunk_tokens):
    def fits(piece):
        count = len(budget.tokenizer.encode(piece, add_special_tokens=False))
        return count <= chunk_tokens and budget.fits(prompt(piece, "map", config["language"]), config["map_output_tokens"])
    chunks = chunk_document(text, fits)
    for chunk in chunks:
        if not fits(chunk):
            raise AssertionError("Chunk exceeded its requested token/context budget.")
    return chunks

def reduce_level(summaries, fits, call, level):
    """Group ordered summaries, then replace each group with its Ollama summary."""
    groups = pack_parts(summaries, fits)
    groups = [call("reduce", level, i + 1, group) for i, group in enumerate(groups)]
    return groups

def source_name(text, candidates):
    for name in candidates:
        if name and (ROOT / name).is_file() and (ROOT / name).read_text(encoding="utf-8").strip() == text:
            return name
    return None

def create_run(label, config, document, reference, budget, chunks):
    folder = ROOT / "results" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + label)
    folder.mkdir(parents=True, exist_ok=False)
    source = source_name(document, [config["document_path"], "data/comparison_part.txt"])
    target = source_name(reference, [config["reference_path"]])
    write_json(folder / "config.json", {**config, "run_label": label,
               "document_path": source, "reference_path": target})
    write_json(folder / "inputs.json", {
        "document": source,
        "document_sha256": hashlib.sha256(document.encode()).hexdigest(),
        "reference": target, "document_tokens": len(budget.tokenizer.encode(document, add_special_tokens=False)),
        "reference_sha256": hashlib.sha256(reference.encode()).hexdigest(),
        "chunk_count": len(chunks), "chunk_content_tokens": [len(budget.tokenizer.encode(c, add_special_tokens=False)) for c in chunks],
    })
    write_json(folder / "status.json", {"status": "running"})
    (folder / "reference.txt").write_text(reference + "\n", encoding="utf-8")
    write_json(folder / "chunks.json", [{"id": i + 1, "text": chunk,
                "content_tokens": len(budget.tokenizer.encode(chunk, add_special_tokens=False)),
                "prompt_tokens": budget.count(prompt(chunk, "map", config["language"]))}
                for i, chunk in enumerate(chunks)])
    return folder

def execute(config, document, reference, label, chunk_tokens, *, show_maps=False):
    config = {**config, "chunk_tokens": chunk_tokens}
    budget, tokenizer = tokenizer_and_budget(config)
    chunks = split_for(document, budget, config, chunk_tokens)
    folder = create_run(label, config, document, reference, budget, chunks)
    client = LocalOllama(config)
    raw_info = client.model_info()
    info = {"model_tag": config["model"], "details": raw_info.get("details", {}),
            "ollama_version": client.session.get(client.url + "/api/version", timeout=15).json()["version"],
            "generation": {**{key: config[key] for key in ("temperature", "seed", "top_k", "top_p", "min_p", "repeat_penalty", "num_ctx")},
                           "map_num_predict": config["map_output_tokens"], "reduce_num_predict": config["reduce_output_tokens"]}}
    write_json(folder / "model_info.json", info)
    calls = folder / "calls.jsonl"
    with calls.open("w", encoding="utf-8") as log:
        count = 0
        def call(phase, level, index, value):
            nonlocal count
            messages = prompt(value, phase, config["language"])
            output_tokens = config["map_output_tokens"] if phase == "map" else config["reduce_output_tokens"]
            if not budget.fits(messages, output_tokens):
                raise ValueError(f"{phase} input exceeds num_ctx after output and safety reserves.")
            entry = {"phase": phase, "level": level, "index": index,
                     "estimated_prompt_tokens": budget.count(messages), "input": value,
                     "instruction": messages[0]["content"],
                     "request_options": {**{key: config[key] for key in ("temperature", "seed", "top_k", "top_p", "min_p", "repeat_penalty", "num_ctx")},
                                        "num_predict": output_tokens, "think": False}}
            try:
                response = client.chat(messages, config["temperature"], config["seed"], output_tokens)
                if response.get("done_reason") == "length":
                    raise RuntimeError("Ollama truncated this summary at the output-token limit.")
                actual = response.get("prompt_eval_count", 0)
                if actual and actual + output_tokens + config["safety_tokens"] > config["num_ctx"]:
                    raise RuntimeError("Ollama prompt token count violates the reserved context budget.")
                entry["response"] = response
                text = response["message"]["content"].strip()
                if not text:
                    raise RuntimeError("Ollama returned an empty summary.")
                if show_maps and phase == "map":
                    print(f"\nMAP {index}/{len(chunks)}\n{text}", flush=True)
                return text
            except Exception as error:
                entry["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                count += 1
                log.write(json.dumps(entry, ensure_ascii=False) + "\n")
                log.flush()
        try:
            print(f"{label}: {len(chunks)} chunks, target {chunk_tokens} tokens", flush=True)
            maps = [call("map", 0, i + 1, chunk) for i, chunk in enumerate(chunks)]
            write_json(folder / "map_summaries.json", maps)
            summaries = maps
            for level in range(1, config["max_reduce_levels"] + 1):
                fits_reduce = lambda piece: budget.fits(prompt(piece, "reduce", config["language"]), config["reduce_output_tokens"])
                reduced = reduce_level(summaries, fits_reduce, call, level)
                write_json(folder / f"reduce_level_{level}.json", reduced)
                if len(reduced) == 1:
                    (folder / "summary.txt").write_text(reduced[0] + "\n", encoding="utf-8")
                    scores = rouge(reference, reduced[0])
                    write_json(folder / "metrics.json", scores)
                    try:
                        loaded = client.session.get(client.url + "/api/ps", timeout=15).json().get("models", [])
                        info["loaded_runtime"] = next(({"name": m.get("name"), "size": m.get("size"),
                            "size_vram": m.get("size_vram"), "context_length": m.get("context_length")}
                            for m in loaded if m.get("name") == config["model"]), None)
                        write_json(folder / "model_info.json", info)
                    except Exception:
                        pass
                    write_json(folder / "status.json", {"status": "complete", "map_chunks": len(chunks),
                               "reduce_levels": level, "inference_calls": count})
                    print(f"Completed {label}: ROUGE-1/2/L F1 = " + ", ".join(f"{scores[k]['f1']:.3f}" for k in ("rouge1", "rouge2", "rougeL")), flush=True)
                    return folder
                old_count = sum(len(tokenizer.encode(item)) for item in summaries)
                new_count = sum(len(tokenizer.encode(item)) for item in reduced)
                if new_count >= old_count:
                    raise RuntimeError("Reduce did not compress the summaries; refusing a partial master summary.")
                summaries = reduced
            raise RuntimeError("Maximum reduce levels reached without one final master summary.")
        except Exception as error:
            write_json(folder / "status.json", {"status": "failed", "error": str(error)})
            raise

def prefix_for(document, budget, config):
    tokenizer = budget.tokenizer
    tokens = tokenizer.encode(document, add_special_tokens=False)
    fit = lambda value: budget.fits(prompt(value, "baseline", config["language"]), config["reduce_output_tokens"])
    low, high = 1, len(tokens)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = tokenizer.decode(tokens[:middle])
        if fit(candidate):
            low = middle
        else:
            high = middle - 1
    return tokenizer.decode(tokens[:low])

def baseline(config, document, reference, label="naive_baseline"):
    config = {**config, "chunk_tokens": None}
    budget, tokenizer = tokenizer_and_budget(config)
    truncated = prefix_for(document, budget, config)
    low = len(tokenizer.encode(truncated, add_special_tokens=False))
    folder = create_run(label, config, document, reference, budget, [truncated])
    write_json(folder / "chunks.json", [{"id": 1, "text": truncated, "content_tokens": low}])
    client = LocalOllama(config)
    raw_info = client.model_info()
    info = {"model_tag": config["model"], "details": raw_info.get("details", {}),
            "ollama_version": client.session.get(client.url + "/api/version", timeout=15).json()["version"],
            "generation": {**{key: config[key] for key in ("temperature", "seed", "top_k", "top_p", "min_p", "repeat_penalty", "num_ctx")},
                           "num_predict": config["reduce_output_tokens"]}}
    write_json(folder / "model_info.json", info)
    messages = prompt(truncated, "baseline", config["language"])
    try:
        response = client.chat(messages, config["temperature"], config["seed"], config["reduce_output_tokens"])
        if response.get("done_reason") == "length":
            raise RuntimeError("Ollama truncated the baseline summary.")
        if response.get("prompt_eval_count", 0) + config["reduce_output_tokens"] + config["safety_tokens"] > config["num_ctx"]:
            raise RuntimeError("Baseline prompt exceeded the context budget.")
    except Exception as error:
        write_json(folder / "status.json", {"status": "failed", "error": str(error)})
        raise
    summary = response["message"]["content"].strip()
    (folder / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    (folder / "calls.jsonl").write_text(json.dumps({"phase": "baseline", "input_tokens": low,
        "input": truncated, "instruction": messages[0]["content"],
        "request_options": {**{key: config[key] for key in ("temperature", "seed", "top_k", "top_p", "min_p", "repeat_penalty", "num_ctx")},
                            "num_predict": config["reduce_output_tokens"], "think": False},
        "response": response}, ensure_ascii=False) + "\n", encoding="utf-8")
    scores = rouge(reference, summary)
    write_json(folder / "metrics.json", scores)
    try:
        loaded = client.session.get(client.url + "/api/ps", timeout=15).json().get("models", [])
        info["loaded_runtime"] = next(({"name": m.get("name"), "size": m.get("size"),
            "size_vram": m.get("size_vram"), "context_length": m.get("context_length")}
            for m in loaded if m.get("name") == config["model"]), None)
        write_json(folder / "model_info.json", info)
    except Exception:
        pass
    write_json(folder / "status.json", {"status": "complete", "baseline": "document prefix truncated to fit one request",
                                         "input_tokens": low, "inference_calls": 1})
    print(f"Baseline input: {low} tokens | ROUGE-1/2/L F1 = " + ", ".join(f"{scores[k]['f1']:.3f}" for k in ("rouge1", "rouge2", "rougeL")), flush=True)
    return folder

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preview", "map-reduce", "baseline"], nargs="?", default="preview")
    parser.add_argument("--document", type=Path, default=ROOT / "data/document.txt")
    parser.add_argument("--reference", type=Path, default=ROOT / "data/reference.txt")
    parser.add_argument("--chunk-tokens", type=int, default=None)
    parser.add_argument("--label", default=None)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = read_json(ROOT / "config.json")
    document = args.document.read_text(encoding="utf-8").strip()
    reference = args.reference.read_text(encoding="utf-8").strip()
    budget, tokenizer = tokenizer_and_budget(config)
    document_tokens = len(tokenizer.encode(document, add_special_tokens=False))
    if args.stage == "preview":
        for size in [args.chunk_tokens or config["chunk_tokens"], max(400, (args.chunk_tokens or config["chunk_tokens"]) // 2)]:
            chunks = split_for(document, budget, config, size)
            print(f"num_ctx={config['num_ctx']} | full_document_tokens={document_tokens} | target_chunk_tokens={size} | chunks={len(chunks)} | max_prompt_tokens={max(budget.count(prompt(c,'map',config['language'])) for c in chunks)}")
        print(f"Model max context: {config['model_max_context']} | full document = {document_tokens/config['num_ctx']:.2f} x experiment context")
        print("Preview only: no model requests were made.")
        return
    if not args.execute:
        parser.error("A model call uses the local Ollama/GPU. Re-run this stage with --execute when ready.")
    if args.stage == "baseline":
        baseline(config, document, reference, args.label or "naive_baseline")
    else:
        execute(config, document, reference, args.label or "map_reduce", args.chunk_tokens or config["chunk_tokens"])

if __name__ == "__main__":
    main()
