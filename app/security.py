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


class InputSanitizer:
    def check(self, text):
        return injection.search(text) is None


class PIIDetector:
    def detect(self, text):
        return {
            label: matches
            for label, pattern in patterns.items()
            if (matches := re.findall(pattern, text))
        }

    def mask(self, text):
        for label, pattern in patterns.items():
            text = re.sub(pattern, f"[{label}]", text)
        return text


class OutputValidator:
    def __init__(self, detector):
        self.detector = detector

    def validate(self, text):
        return self.detector.mask(text)


class SecurityPipeline:
    def __init__(self):
        self.sanitizer = InputSanitizer()
        self.detector = PIIDetector()
        self.validator = OutputValidator(self.detector)

    def check_input(self, text):
        return self.sanitizer.check(text), self.detector.mask(text)

    def check_output(self, text):
        return self.validator.validate(text)
