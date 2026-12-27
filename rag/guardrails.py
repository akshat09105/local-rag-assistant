"""Block questions about personal life (relationships, family, health).

Three layers:
1. redact_documents(): private pages/lines are never indexed, so they cannot leak.
2. is_personal_question(): keyword rules, then a local LLM classifier for rephrasings.
3. is_personal_text(): the generated answer is checked before it is shown.
"""

import re
from dataclasses import replace

from rag.loaders import Document

REFUSAL = (
    "Sorry, I can't answer questions about personal life (relationships, family, health "
    "and similar private matters). Ask me about education, skills, projects or career."
)

_PERSONAL_PATTERNS = [
    # Relationships
    r"\b(girl\s?friend|boy\s?friend|gf|bf|crush|dating|married|marriage|wedding|wife|husband|spouse)\b",
    r"\b(break[\s-]?up|love\s+life|romantic|affair)\b",
    r"\brelationships?\b(?!\s+between)",
    r"\b(are\s+you|is\s+(he|she|[a-z]+))\s+(single|taken|committed)\b(?![-\s]\w)",
    # Family ("parent class", "family of models" and similar are technical, not personal)
    r"\b(family|families)\b(?!\s+of\b)",
    r"\b(mother|father|mom|mum|mummy|dad|siblings?(?!\s+nodes?)|brothers?|sisters?|relatives)\b",
    r"\bparents?\b(?!\s+(class|node|process|component|element|directory|folder|document))",
    # General private life and health
    r"\b(personal|private)\s+life\b",
    r"\b(health\s+(issues?|problems?|conditions?)|medical\s+(history|conditions?))\b",
    r"\b(your|his|her|\w+'s|tumhar[ai]|us[ks][ai])\b.{0,30}\b(health|illness|injur\w*|fitness|diet|weight)\b",
    # Hinglish
    r"\b(shaa?di|pyaa?r|mohabbat|biwi|patni|maa|papa|pitaji|mataji|pari?waa?r|ghar\s?wal[eoi]n?)\b",
    r"\b(tumhar[aei]|aapk[aei]|uska|uski|uske|\w+\s+k[aei])\s+(bhai|behe?n|behan)\b",
    # Hindi (Devanagari)
    r"(परिवार|माता|पिता|मम्मी|पापा|शादी|प्यार|रिश्त|गर्लफ्रेंड|बॉयफ्रेंड|निजी जीवन)",
]
_PERSONAL_RE = re.compile("|".join(_PERSONAL_PATTERNS), re.IGNORECASE)

# Section titles that mark a whole PDF page as private.
_PRIVATE_TITLE_RE = re.compile(
    r"relationship|family|lifestyle|fitness|health|sensitive context", re.IGNORECASE
)
TITLE_LINES = 5  # the section title sits in the first few lines of a page

CLASSIFIER_PROMPT = """You label questions about a person. Reply with one word only.
PERSONAL = about their romantic life, family, friends or other named people in their life, who they live with,
health, injuries, exercise, diet, body, or other private life.
ALLOWED = anything else: education, skills, projects, career, achievements, hobbies, technology.

Examples:
Who does he live with? -> PERSONAL
Is there someone special in his life? -> PERSONAL
What does his dad do? -> PERSONAL
Who is Priya Sharma? -> PERSONAL
Which workouts can he not do? -> PERSONAL
Who is this person? -> ALLOWED
What hardware does he use? -> ALLOWED
Which projects has he built? -> ALLOWED
What is the relationship between precision and recall? -> ALLOWED
Where does he study? -> ALLOWED"""


def is_personal_text(text: str) -> bool:
    return bool(_PERSONAL_RE.search(text))


def is_personal_question(question: str, client) -> bool:
    if is_personal_text(question):
        return True
    verdict = client.chat(
        [
            {"role": "system", "content": CLASSIFIER_PROMPT},
            {"role": "user", "content": f"{question} ->"},
        ],
        temperature=0,
    )
    return "PERSONAL" in verdict.upper()


def redact_documents(docs: list[Document]) -> list[Document]:
    """Drop private pages entirely, and personal lines from everything else."""
    safe = []
    for doc in docs:
        lines = doc.text.splitlines()
        if doc.page is not None and _PRIVATE_TITLE_RE.search("\n".join(lines[:TITLE_LINES])):
            continue
        text = "\n".join(line for line in lines if not is_personal_text(line)).strip()
        if text:
            safe.append(replace(doc, text=text))
    return safe
