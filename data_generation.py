import os
import json
import time
from typing import Any
from google import genai
from dotenv import load_dotenv

load_dotenv()

# Initialize the Gemini API client
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Define the model to use
model = "gemini-2.5-flash"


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
        raise ValueError("No JSON object or array found in model response.")

    cleaned = cleaned[min(start_candidates):]
    value, _ = json.JSONDecoder().raw_decode(cleaned)
    return value


def normalize_pairs(payload: Any) -> list[dict]:
    if isinstance(payload, dict) and "pairs" in payload:
        payload = payload["pairs"]

    if isinstance(payload, str):
        payload = extract_json_value(payload)

    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON array of pairs, got {type(payload).__name__}.")

    normalized: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            raise ValueError("Each pair must be a JSON object.")
        normalized.append(item)
    return normalized


def prompt_generator(disability_type: str, user_type: str, task_focus: str) -> str:
    return f"""
You are generating training data for a preference learning (DPO) dataset 
focused on assistive technology (AT).

Generate 20 preference pairs under these STRICT constraints:

DISABILITY TYPE: {disability_type}
USER TYPE: {user_type}
TASK FOCUS: {task_focus}

Rules:
- Every prompt must reflect the disability type, user type, and task focus above
- Chosen: specific, expert, names real tools/standards, actionable
- Rejected: vague, generic, plausible-sounding but unhelpful
- Do NOT use the same AT tool name more than 3 times across all 20 pairs
- Do NOT repeat sentence structures in rejected responses
- Both responses: 3-5 sentences

Return ONLY a JSON array, no markdown, no backticks.
"""


# Rotation table (40 batches)
ROTATIONS = [
    (1, "low vision", "end user", "tool recommendation"),
    (2, "blindness", "developer", "ARIA and web accessibility"),
    (3, "motor impairment", "IT admin", "software configuration"),
    (4, "cognitive disability", "teacher", "classroom AT setup"),
    (5, "hearing impairment", "occupational therapist", "workplace accommodation"),
    (6, "dyslexia", "caregiver", "reading and writing tools"),
    (7, "ALS", "procurement officer", "enterprise AT purchasing"),
    (8, "color blindness", "developer", "UI design standards"),
    (9, "tremor", "end user", "input device alternatives"),
    (10, "multiple disabilities", "occupational therapist", "combined AT strategies"),
    (11, "low vision", "developer", "mobile accessibility"),
    (12, "blindness", "IT admin", "screen reader deployment"),
    (13, "motor impairment", "end user", "switch access and eye tracking"),
    (14, "cognitive disability", "caregiver", "simplified interface tools"),
    (15, "hearing impairment", "developer", "captioning and audio alternatives"),
    (16, "dyslexia", "end user", "text to speech tools"),
    (17, "ADHD", "teacher", "focus and organization tools"),
    (18, "low vision", "procurement officer", "cost and licensing"),
    (19, "blindness", "end user", "braille display options"),
    (20, "motor impairment", "developer", "keyboard navigation standards"),
    (21, "cognitive disability", "IT admin", "enterprise cognitive AT tools"),
    (22, "hearing impairment", "end user", "real time captioning"),
    (23, "ALS", "end user", "eye tracking and AAC devices"),
    (24, "dyslexia", "developer", "accessible document formats"),
    (25, "tremor", "developer", "pointer and mouse alternatives"),
    (26, "low vision", "teacher", "classroom magnification tools"),
    (27, "blindness", "developer", "screen reader API integration"),
    (28, "motor impairment", "caregiver", "home environment AT setup"),
    (29, "cognitive disability", "end user", "memory and navigation aids"),
    (30, "hearing impairment", "IT admin", "enterprise captioning deployment"),
    (31, "ADHD", "end user", "distraction reduction tools"),
    (32, "low vision", "IT admin", "display and contrast settings"),
    (33, "blindness", "procurement officer", "AT evaluation frameworks"),
    (34, "motor impairment", "teacher", "accessible assessment tools"),
    (35, "multiple disabilities", "developer", "cross-disability accessibility"),
    (36, "color blindness", "end user", "color correction tools"),
    (37, "ALS", "developer", "AAC software integration"),
    (38, "dyslexia", "IT admin", "enterprise reading tool deployment"),
    (39, "cognitive disability", "developer", "plain language and UX standards"),
    (40, "hearing impairment", "caregiver", "home captioning and alert system"),
    (41, "executive dysfunction", "developer", "cognitive bias reduction tools"),
    (42, "executive dysfunction", "end user", "time management and organization tools"),
    (43, "speech impairment", "developer", "voice recognition and text-to-speech"),
    (44, "speech impairment", "end user", "speech-to-text and dictation tools"),
    (45, "physical disability", "developer", "assistive device integration"),
    (46, "physical disability", "end user", "head tracking and gesture recognition"),
    (47, "therapy", "developer", "cognitive behavioral therapy tools"),
    (48, "therapy", "end user", "language learning and literacy tools"),
    (49, "deafblindness", "developer", "voice control and gesture recognition"),
    (50, "deafblindness", "end user", "real time tactile and auditory feedback"),

]


def main():
    output_path = "dpo_batches.jsonl"

    # Collect already-completed batch IDs so we can skip them
    completed_ids: set[int] = set()
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as existing:
            for line in existing:
                line = line.strip()
                if line:
                    try:
                        completed_ids.add(json.loads(line)["batch_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
        print(f"Resuming — {len(completed_ids)} batch(es) already done: {sorted(completed_ids)}")

    with open(output_path, "a", encoding="utf-8") as f:
        for batch_id, disability_type, user_type, task_focus in ROTATIONS:
            if batch_id in completed_ids:
                print(f"Skipping batch {batch_id} (already completed)")
                continue

            # Build prompt for this rotation
            prompt = prompt_generator(disability_type, user_type, task_focus)

            # Call Gemini API
            response = client.models.generate_content(model=model, contents=prompt)

            raw = response.text.strip()
            try:
                payload = extract_json_value(raw)
                pairs = normalize_pairs(payload)
            except Exception as exc:
                raise ValueError(
                    f"Batch {batch_id} returned invalid JSON and could not be normalized."
                ) from exc

            record = {
                "batch_id": batch_id,
                "disability_type": disability_type,
                "user_type": user_type,
                "task_focus": task_focus,
                "pairs": pairs,
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"Completed batch {batch_id}")

            # Respectful pause between API requests
            time.sleep(15)


if __name__ == "__main__":
    main()