from __future__ import annotations

import json
import logging
import time
from typing import Any, Literal, Protocol, Type, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class EmbeddingProvider(Protocol):
    """Protocol for text embedding providers."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class LLMProvider(Protocol):
    """Protocol for generative LLM providers with structured Pydantic output support."""

    def generate_text(self, prompt: str, system_instruction: str | None = None, temperature: float | None = None) -> str: ...

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> T: ...


class ConfigurationError(RuntimeError):
    """Raised when required provider configuration (such as GOOGLE_API_KEY) is missing."""


class GeminiEmbeddingProvider:
    """Official google-genai embedding provider supporting task_type and MRL dimensions."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 64,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self.max_retries = max_retries
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ConfigurationError(
                    "GOOGLE_API_KEY is not configured. Add it to .env or backend/.env."
                )
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_batch(
        self,
        texts: list[str],
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        from google.genai import types

        client = self._get_client()
        config_kwargs: dict[str, Any] = {"output_dimensionality": self.output_dimensionality}
        if "embedding-2" not in self.model:
            config_kwargs["task_type"] = task_type
        config = types.EmbedContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                return [list(emb.values) for emb in response.embeddings]
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = min(2.0 ** attempt, 8.0)
                    logger.warning(
                        "Embedding request failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"Failed to compute embeddings with {self.model}: {last_exc}") from last_exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]


class GeminiLLMProvider:
    """Official google-genai LLM provider with retries and native Pydantic structured output."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        default_temperature: float = 0.1,
        max_retries: int = 3,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.default_temperature = default_temperature
        self.max_retries = max_retries
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.api_key:
                raise ConfigurationError(
                    "GOOGLE_API_KEY is not configured. Add it to .env or backend/.env."
                )
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_with_retry(self, fn: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = min(2.0 ** attempt, 8.0)
                    logger.warning(
                        "Gemini LLM request failed (attempt %d/%d): %s. Retrying in %.1fs",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"LLM generation failed with {self.model}: {last_exc}") from last_exc

    def generate_text(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> str:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            temperature=self.default_temperature if temperature is None else temperature,
            system_instruction=system_instruction,
        )

        def _invoke() -> str:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            return (response.text or "").strip()

        return self._call_with_retry(_invoke)

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> T:
        from google.genai import types

        client = self._get_client()
        config = types.GenerateContentConfig(
            temperature=self.default_temperature if temperature is None else temperature,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
        )

        def _invoke() -> T:
            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise ValueError(f"Empty response while expecting {schema.__name__}")
            return schema.model_validate(json.loads(raw_text))

        return self._call_with_retry(_invoke)
