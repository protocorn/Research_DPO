# check_dataset.py
import json
from collections import Counter

pairs = []
with open("dpo_clean.jsonl") as f:
    for line in f:
        if line.strip():
            pairs.append(json.loads(line))

print(f"Total pairs: {len(pairs)}")

# Length check
chosen_lens = [len(p["chosen"]) for p in pairs]
rejected_lens = [len(p["rejected"]) for p in pairs]
print(f"Avg chosen length:   {sum(chosen_lens)/len(chosen_lens):.0f} chars")
print(f"Avg rejected length: {sum(rejected_lens)/len(rejected_lens):.0f} chars")

# Chosen should be longer on average (more specific = more words)
if sum(chosen_lens) > sum(rejected_lens):
    print("Chosen responses are longer on average (good)")
else:
    print("WARNING: Rejected responses are longer — check for flipped pairs")

# Tool name coverage
tools = ["jaws", "nvda", "voiceover", "zoomtext", "dragon",
         "seeing ai", "envision", "narrator", "braille"]
tool_counts = Counter()
for p in pairs:
    for tool in tools:
        if tool in p["chosen"].lower():
            tool_counts[tool] += 1

print(f"\nTool coverage in chosen responses:")
for tool, count in tool_counts.most_common():
    bar = "█" * (count // 5)
    print(f"  {tool:<15} {count:>4}  {bar}")

# Diversity check — no prompt should start the same way
starts = [" ".join(p["prompt"].split()[:12]) for p in pairs]
dupes = {k: v for k, v in Counter(starts).items() if v > 2}
if dupes:
    print(f"\n{len(dupes)} near-duplicate prompt starts found")
    print(dupes)
else:
    print(f"\nNo near-duplicate prompts detected")