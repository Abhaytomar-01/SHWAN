"""SHWAN's model-assisted intelligence and task orchestration layer."""

from .engine import IntelligenceEngine, IntelligenceResult
from .ollama_client import OllamaClient

__all__ = ["IntelligenceEngine", "IntelligenceResult", "OllamaClient"]
