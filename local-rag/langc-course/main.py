"""
Setup check for the course environment.

Uses OpenAI and Anthropic when those keys are present. Otherwise it calls the
local Ollama models so the same check still works offline.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _ollama_reply(prompt: str) -> str:
    from langchain_ollama import ChatOllama

    model = os.getenv("PRIMARY_MODEL", "qwen3:8b")
    llm = ChatOllama(model=model, temperature=0, reasoning=False)
    return str(llm.invoke(prompt).content)


def main() -> None:
    prompt = "Reply with exactly: Setup complete!"
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    if openai_key:
        from langchain_openai import ChatOpenAI

        response = ChatOpenAI(model="gpt-4o-mini", temperature=0).invoke(prompt)
        print(f"Response from ChatOpenAI: {response.content}")
    else:
        print(f"Response from Ollama: {_ollama_reply(prompt)}")

    if anthropic_key:
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError:
            print("Anthropic key is set, but langchain-anthropic is not installed.")
        else:
            response = ChatAnthropic(model="claude-sonnet-4-5", temperature=0).invoke(prompt)
            print(f"Response from ChatAnthropic: {response.content}")
    else:
        print("Anthropic key not set; skipped the second provider check.")

    print("Setup complete!")


if __name__ == "__main__":
    main()
