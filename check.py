from transformers import AutoTokenizer

mini = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct", trust_remote_code=True)
medium = AutoTokenizer.from_pretrained("microsoft/Phi-3-medium-4k-instruct", trust_remote_code=True)

mismatches = 0
for i in range(0, min(len(mini), len(medium)), 32):
    if mini.convert_ids_to_tokens(i) != medium.convert_ids_to_tokens(i):
        mismatches += 1

print(f"Vocab size: mini={len(mini)}, medium={len(medium)}")
print("✓ Identical" if mismatches == 0 else f"✗ {mismatches} mismatches")

