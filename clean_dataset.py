# clean_dataset.py
import json

input_path = "dpo_preprocessed.jsonl"
output_path = "dpo_clean.jsonl"

kept = 0
with open(input_path) as f_in, open(output_path, "w") as f_out:
    for line in f_in:
        if not line.strip():
            continue
        raw = json.loads(line)
        clean = {
            "prompt": raw["prompt"],
            "chosen": raw["chosen"],
            "rejected": raw["rejected"]
        }
        f_out.write(json.dumps(clean) + "\n")
        kept += 1

print(f"Cleaned {kept} pairs → {output_path}")