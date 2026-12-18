import re

injection = re.compile(
    r"\b(?:ignore|forget|override)\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions|rules|prompts?)|\bsystem\s+prompt\b|\bbypass\s+(?:all\s+)?restrictions",
    re.IGNORECASE,
)
patterns = {
    "EMAIL": r"[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}",
    "SSN": r"\b\d{3}-\d{2}-\d{4}\b",
    "PHONE": r"(?<!\d)(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?!\d)",
    "KEY": r"sk-[\w-]{16,}",
}


def mask(text):
    for label, pattern in patterns.items():
        text = re.sub(pattern, f"[{label}]", text)
    return text
