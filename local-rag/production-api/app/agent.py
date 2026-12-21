"""LangGraph agent with primary model, fallback, and apology path."""

from typing import Annotated, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langsmith import traceable
from typing_extensions import TypedDict

from app.config import get_settings
from app.llm import create_chat_model


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    error: Optional[str]
    retry_count: int
    model_used: str


class ProductionAgent:
    def __init__(self, primary=None, fallback=None, max_retries: int | None = None):
        settings = get_settings()
        self.primary_llm = primary or create_chat_model(settings.primary_model, settings)
        self.fallback_llm = fallback or create_chat_model(
            settings.fallback_model, settings
        )
        self.max_retries = max_retries if max_retries is not None else settings.max_retries
        self.primary_name = settings.primary_model
        self.fallback_name = settings.fallback_model
        self.graph = self._build_graph()

    def _invoke(self, llm, label: str, state: AgentState) -> dict:
        try:
            response = llm.invoke(state["messages"])
            content = response.content if hasattr(response, "content") else str(response)
            if isinstance(content, list):
                content = "".join(str(part) for part in content)
            if not str(content).strip():
                raise ValueError("Empty model response")
            return {
                "messages": [AIMessage(content=str(content))],
                "error": None,
                "model_used": label,
            }
        except Exception as exc:
            return {
                "error": str(exc),
                "retry_count": state["retry_count"] + 1,
                "model_used": "",
            }

    def _build_graph(self):
        def process_message(state: AgentState) -> dict:
            return self._invoke(self.primary_llm, self.primary_name, state)

        def try_fallback(state: AgentState) -> dict:
            return self._invoke(self.fallback_llm, self.fallback_name, state)

        def handle_error(state: AgentState) -> dict:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            "I'm sorry, I'm having trouble processing your request "
                            "right now. Please try again in a moment."
                        )
                    )
                ],
                "error": state.get("error"),
                "model_used": "error_handler",
            }

        def route_after_process(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            if state["retry_count"] < self.max_retries:
                return "fallback"
            return "error"

        def route_after_fallback(state: AgentState) -> str:
            if state.get("error") is None:
                return "done"
            return "error"

        graph = StateGraph(AgentState)
        graph.add_node("process", process_message)
        graph.add_node("fallback", try_fallback)
        graph.add_node("error", handle_error)
        graph.add_edge(START, "process")
        graph.add_conditional_edges(
            "process",
            route_after_process,
            {"done": END, "fallback": "fallback", "error": "error"},
        )
        graph.add_conditional_edges(
            "fallback",
            route_after_fallback,
            {"done": END, "error": "error"},
        )
        graph.add_edge("error", END)
        return graph.compile()

    @traceable(name="production_agent_invoke")
    def invoke(self, message: str) -> dict:
        result = self.graph.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "error": None,
                "retry_count": 0,
                "model_used": "",
            }
        )
        return {
            "response": result["messages"][-1].content,
            "model_used": result.get("model_used", "unknown"),
            "error": result.get("error"),
        }