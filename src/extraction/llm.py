"""Gemini client, adapted from ShiftWise (extractor.py): same library, same GOOGLE_API_KEY variable."""
import os
from typing import Protocol

from pydantic import BaseModel

DEFAULT_MODEL = "gemini-3.8-flash"
LLM_TIMEOUT_S = 120.0  # per HTTP call
LLM_MAX_RETRIES = 2   # transport-level retries (429/503), separate from the repair loop


class JsonModel(Protocol):
    """What the pipeline needs from a model. Tests pass a fake."""

    def generate(self, system: str, user: str, schema: type[BaseModel]) -> str:
        """Return the raw JSON text, before any validation."""


class GeminiModel:
    def __init__(self, model: str | None = None, temperature: float | None = None):
        from dotenv import load_dotenv
        from langchain_google_genai import ChatGoogleGenerativeAI

        load_dotenv()
        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise SystemExit("Set GOOGLE_API_KEY (environment variable or .env file) to call Gemini")
        self.name = model or os.getenv("EXTRACTION_MODEL") or DEFAULT_MODEL
        # Recent Gemini models use fixed sampling and ignore temperature, so it is only sent when asked for
        options = {} if temperature is None else {"temperature": temperature}
        self._llm = ChatGoogleGenerativeAI(model=self.name, timeout=LLM_TIMEOUT_S,
                                           max_retries=LLM_MAX_RETRIES, **options)

    def generate(self, system: str, user: str, schema: type[BaseModel]) -> str:
        # include_raw: the pipeline validates the text itself, so first-attempt validity can be measured
        chain = self._llm.with_structured_output(schema, method="json_schema", include_raw=True)
        return chain.invoke([("system", system), ("human", user)])["raw"].text
