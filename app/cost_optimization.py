"""Estimate prompt size locally and track actual usage returned by Ollama."""


class TokenBudget:
    def __init__(self, max_tokens_per_request=6000):
        self.max_per_request = max_tokens_per_request
        self.remaining = max_tokens_per_request
        self.total_input = 0
        self.total_output = 0

    @staticmethod
    def estimate_tokens(text):
        # Conservative byte-based estimate. Actual counts come from the model.
        return len(text.encode("utf-8"))

    def check_budget(self, text):
        estimate = self.estimate_tokens(text)
        return estimate <= self.remaining, estimate

    def reserve(self, text):
        fits, estimate = self.check_budget(text)
        if fits:
            self.remaining -= estimate
        return fits

    def record_usage(self, input_tokens, output_tokens):
        self.total_input += input_tokens
        self.total_output += output_tokens

    def get_stats(self):
        return {"input_tokens": self.total_input, "output_tokens": self.total_output}
