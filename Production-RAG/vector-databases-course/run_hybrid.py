"""Compatibility entry point for the original LangChain schema import."""
import runpy
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core import documents

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    load_dotenv(root / ".env")
    sys.modules.setdefault("langchain.schema", documents)
    runpy.run_path(str(root / "hybrid_search/final_production.py"), run_name="__main__")
