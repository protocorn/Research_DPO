import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def extract_json_value(text: str) -> Any:
    cleaned = strip_code_fences(text)
    start_candidates = [idx for idx in (cleaned.find("["), cleaned.find("{")) if idx != -1]
    if not start_candidates:
        raise ValueError("No JSON object or array found.")

    cleaned = cleaned[min(start_candidates):]
    value, _ = json.JSONDecoder().raw_decode(cleaned)
    return value


def normalize_pairs(payload: Any) -> list[dict]:
    if isinstance(payload, dict) and "pairs" in payload:
        payload = payload["pairs"]

    if isinstance(payload, str):
        payload = extract_json_value(payload)

    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array for pairs, got {type(payload).__name__}.")

    normalized: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each pair must be a JSON object.")
        if not {"prompt", "chosen", "rejected"}.issubset(item):
            raise ValueError("Each pair must contain prompt, chosen, and rejected fields.")
        normalized.append(item)
    return normalized


def parse_batch_line(line: str, line_no: int) -> dict:
    payload = extract_json_value(line)
    if not isinstance(payload, dict):
        raise ValueError(f"Line {line_no}: expected a JSON object at the top level.")

    pairs = normalize_pairs(payload.get("pairs"))
    payload = dict(payload)
    payload["pairs"] = pairs
    return payload


def flatten_records(records: Iterable[dict]) -> list[dict]:
    rows: list[dict] = []
    for record in records:
        base = {
            "batch_id": record["batch_id"],
            "disability_type": record["disability_type"],
            "user_type": record["user_type"],
            "task_focus": record["task_focus"],
        }
        for pair_index, pair in enumerate(record["pairs"]):
            row = dict(base)
            row["pair_index"] = pair_index
            row["prompt"] = pair["prompt"]
            row["chosen"] = pair["chosen"]
            row["rejected"] = pair["rejected"]
            for key, value in pair.items():
                if key not in {"prompt", "chosen", "rejected"}:
                    row[key] = value
            rows.append(row)
    return rows


def save_jsonl(rows: Iterable[dict], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_hf_dataset(clean_path: Path):
    try:
        from datasets import load_dataset
    except ImportError:
        return None

    return load_dataset("json", data_files=str(clean_path), split="train")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess the raw DPO JSONL file and load a clean training dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("dpo_batches.jsonl"),
        help="Path to the raw batch-level JSONL file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dpo_preprocessed.jsonl"),
        help="Path to write the cleaned, flattened JSONL file.",
    )
    args = parser.parse_args()

    records: list[dict] = []
    invalid_lines: list[tuple[int, str]] = []

    with args.input.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(parse_batch_line(line, line_no))
            except Exception as exc:
                invalid_lines.append((line_no, str(exc)))

    if invalid_lines:
        print("Skipped invalid lines:")
        for line_no, reason in invalid_lines:
            print(f"  line {line_no}: {reason}")

    rows = flatten_records(records)
    save_jsonl(rows, args.output)
    print(f"Saved {len(rows)} flattened examples to {args.output}")

    hf_dataset = load_hf_dataset(args.output)
    if hf_dataset is not None:
        print(f"Loaded Hugging Face dataset with {len(hf_dataset)} rows")
    else:
        print("datasets package not installed; JSONL was saved successfully.")


if __name__ == "__main__":
    main()
