from app.services.llm.cache import TTLCache
from app.services.llm.chain import LLMChain
from app.services.llm.client import OpenAICompatClient
from app.services.llm.explainer import Explainer


def build_explainer(s) -> Explainer | None:
    """Builds the provider chain from settings. Returns None when no real provider is configured (template only)."""
    clients = []
    for name in (p.strip() for p in s.llm_providers.split(",")):
        if name == "groq" and s.groq_api_key:
            for model in (s.groq_model, s.groq_fallback_model):
                if model:
                    clients.append(OpenAICompatClient(
                        "groq", s.groq_base_url, s.groq_api_key, model,
                        reasoning_effort=s.llm_reasoning_effort, max_tokens=s.llm_max_tokens))
        elif name == "local":
            clients.append(OpenAICompatClient("local", s.local_base_url, "", s.local_model, max_tokens=s.llm_max_tokens))
    if not clients:
        return None
    return Explainer(LLMChain(clients, s), TTLCache(s.llm_cache_size, s.llm_cache_ttl_s))
