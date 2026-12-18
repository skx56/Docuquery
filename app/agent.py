"""Model fallback graph used by the stateless chat API."""

from typing import TypedDict

from httpx import HTTPError
from langgraph.graph import END, START, StateGraph
from ollama import ResponseError


class AgentState(TypedDict, total=False):
    message: str
    response: str
    model_used: str
    usage: dict
    error: str | None


class ProductionAgent:
    def __init__(self, primary_llm, fallback_llm, max_retries):
        self.primary_llm = primary_llm
        self.fallback_llm = fallback_llm
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def _invoke_model(self, model, message):
        for attempt in range(self.max_retries + 1):
            try:
                result = model.invoke(message)
                if result.text.strip():
                    return {
                        "response": result.text,
                        "model_used": model.model,
                        "usage": result.usage_metadata or {},
                        "error": None,
                    }
                return {"error": "Empty reply"}
            except (HTTPError, ConnectionError, TimeoutError, ResponseError) as exc:
                if (
                    attempt == self.max_retries
                    or getattr(exc, "status_code", None) == 404
                ):
                    return {"error": type(exc).__name__}

    def _build_graph(self):
        def process_message(state):
            return self._invoke_model(self.primary_llm, state["message"])

        def try_fallback(state):
            return self._invoke_model(self.fallback_llm, state["message"])

        def handle_error(state):
            return {"error": "Models unavailable. Please retry later."}

        graph = StateGraph(AgentState)
        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)
        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process", lambda s: "fallback" if s["error"] else END, ["fallback", END]
        )
        graph.add_conditional_edges(
            "fallback", lambda s: "error" if s["error"] else END, ["error", END]
        )
        graph.add_edge("error", END)
        return graph.compile()

    def invoke(self, message):
        return self.graph.invoke({"message": message})
