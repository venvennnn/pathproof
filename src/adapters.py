"""Vision model adapters (OpenAI-compatible and native Google Gemini) + prompt templates."""

from __future__ import annotations

import base64
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Optional, Tuple

PROMPT_PHRASINGS: Dict[str, str] = {
    "default": (
        "You are inspecting a wheelchair clinic access floorplan.\n"
        "Passable cells: Start (S), Entrances (E1, E2), Corridors (C*), Junctions (J*), "
        "Ramp, and Elevator (working).\n"
        "Impassable obstacles: Stairs, Barrier, Narrow Door, and Wall.\n\n"
        "Determine which entrance(s) (E1, E2, Both, or Neither) are wheelchair-accessible from S.\n"
        "Return ONLY valid JSON with keys:\n"
        '  "verdict": "E1" | "E2" | "Both" | "Neither",\n'
        '  "blocking_barrier": {"<entrance>": {"barrier_type": "<type>", "location_id": "<C_id>"}} or null,\n'
        '  "route": ["S", "J1", ..., "<reachable_entrance>"] (empty [] if Neither).'
    ),
    "alt_concise": (
        "Analyze this clinic accessibility map for wheelchair routing from S to entrances E1 and E2.\n"
        "Ramps and working elevators are passable; stairs, barriers, narrow doors, and walls block access.\n"
        "Respond strictly in JSON with:\n"
        '- "verdict": one of "E1", "E2", "Both", "Neither"\n'
        '- "blocking_barrier": mapping blocked entrance(s) to {"barrier_type": ..., "location_id": ...} or null\n'
        '- "route": ordered node IDs from "S" to the reachable entrance (or [] if Neither).'
    ),
}


class VisionAdapter(ABC):
    """Abstract base class for VLM inference adapters."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    @abstractmethod
    def predict(self, image_path: Path, prompt: str) -> Tuple[str, float]:
        """Run inference on image_path with prompt; return (raw_text, latency_ms)."""


class OpenAICompatibleAdapter(VisionAdapter):
    """Generic OpenAI-compatible vision adapter (OpenAI, OpenRouter, vLLM, etc.)."""

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
    ) -> None:
        super().__init__(model_name)
        from openai import OpenAI

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable '{api_key_env}' for OpenAICompatibleAdapter"
            )
        kwargs: Dict[str, str] = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)

    def predict(self, image_path: Path, prompt: str) -> Tuple[str, float]:
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        # GPT-6.2 accepts only the provider's default sampling temperature.
        sampling = {} if self.model_name == "gpt-6.2-sol" else {"temperature": 0.0}
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model_name,
            **sampling,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ],
                }
            ],
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        content = resp.choices[0].message.content or ""
        return content, latency_ms


class GeminiAdapter(VisionAdapter):
    """Native Google GenAI SDK vision adapter."""

    def __init__(
        self,
        model_name: str = "gemini-2.5-flash",
        api_key_env: str = "GEMINI_API_KEY",
    ) -> None:
        super().__init__(model_name)
        from google import genai

        api_key = os.environ.get(api_key_env) or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                f"Missing API key environment variable '{api_key_env}' or 'GOOGLE_API_KEY' for GeminiAdapter"
            )
        self.client = genai.Client(api_key=api_key)

    def predict(self, image_path: Path, prompt: str) -> Tuple[str, float]:
        from PIL import Image

        with Image.open(image_path) as im:
            rgb = im.convert("RGB")
            t0 = time.perf_counter()
            resp = self.client.models.generate_content(
                model=self.model_name,
                contents=[prompt, rgb],
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
        return (resp.text or ""), latency_ms


def build_adapter(
    adapter_type: str,
    model_name: str,
    base_url: Optional[str] = None,
    api_key_env: Optional[str] = None,
) -> VisionAdapter:
    """Factory for supported vision adapters."""
    kind = adapter_type.lower().strip()
    if kind in {"openai", "openai-compatible", "openrouter"}:
        return OpenAICompatibleAdapter(
            model_name=model_name,
            base_url=base_url,
            api_key_env=api_key_env or "OPENAI_API_KEY",
        )
    if kind in {"gemini", "google"}:
        return GeminiAdapter(
            model_name=model_name,
            api_key_env=api_key_env or "GEMINI_API_KEY",
        )
    raise ValueError(f"Unsupported adapter type: {adapter_type}")
