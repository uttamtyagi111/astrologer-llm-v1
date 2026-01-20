import json
import random
from itertools import product

output_file = "data/train.jsonl"

planet_facts = {
    "Sun": "symbolizes soul, authority, confidence, and leadership",
    "Moon": "represents emotions, intuition, mental state, and nurturing",
    "Mars": "indicates courage, aggression, energy, and action",
    "Mercury": "governs intelligence, speech, logic, and adaptability",
    "Jupiter": "signifies wisdom, growth, morality, and blessings",
    "Venus": "controls love, beauty, pleasure, and relationships",
    "Saturn": "teaches discipline, karma, patience, and responsibility",
    "Rahu": "creates desire, obsession, ambition, and illusion",
    "Ketu": "promotes detachment, spirituality, and liberation",
}

life_paths = {
    1: "leadership and independence",
    2: "cooperation and emotional balance",
    3: "creativity and expression",
    4: "discipline and structure",
    5: "freedom and adaptability",
    6: "service and responsibility",
    7: "introspection and wisdom",
    8: "power and material success",
    9: "compassion and completion",
}

planet_questions = [
    "Explain the importance of {p} in Vedic astrology",
    "What role does {p} play in a birth chart?",
    "How does {p} influence a person's life?",
    "What does {p} represent according to Vedic astrology?",
    "Describe the astrological significance of {p}",
    "What happens when {p} is strong or weak in a horoscope?"
]

life_path_questions = [
    "What does life path number {n} indicate?",
    "Explain the meaning of numerology life path {n}",
    "How does life path number {n} affect a person?",
    "What personality traits are linked to life path {n}?",
    "Describe the spiritual meaning of life path {n}",
    "What lessons are associated with life path number {n}?"
]

response_templates = [
    "In astrology, {x} {m}. Its influence depends on placement, strength, and aspects.",
    "{x} is known for {m}. It shapes personality, challenges, and life direction.",
    "According to Vedic principles, {x} governs {m} and strongly impacts life outcomes.",
    "{x} represents {m}, guiding a person's decisions and karmic path.",
    "The energy of {x} reflects {m}, influencing experiences and growth."
]

samples = []
used = set()

# Planet samples
for p, m in planet_facts.items():
    for q, r in product(planet_questions, response_templates):
        text = f"### Instruction:\n{q.format(p=p)}\n\n### Response:\n{r.format(x=p, m=m)}"
        if text not in used:
            used.add(text)
            samples.append({"text": text})

# Life path samples
for n, m in life_paths.items():
    for q, r in product(life_path_questions, response_templates):
        text = f"### Instruction:\n{q.format(n=n)}\n\n### Response:\n{r.format(x=f'Life path number {n}', m=m)}"
        if text not in used:
            used.add(text)
            samples.append({"text": text})

# Shuffle and limit
random.shuffle(samples)
samples = samples[:500]

with open(output_file, "w", encoding="utf-8") as f:
    for s in samples:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")

print(f"✅ Generated {len(samples)} UNIQUE astrology samples")
