"""LLM factory.

Returns a LangChain chat model chosen by ``Config.llm_backend``. Like the
embedding factory, both branches return objects that satisfy the same
``BaseChatModel`` interface, so the generation model is swappable without
touching the chain.
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import GROQ_BASE_URL, Config


def build_llm(cfg: Config) -> BaseChatModel:
    """Build the chat model for the configured backend.

    - ``groq``: free hosted model on Groq's OpenAI-compatible API (needs a free
      Groq key; visitors to the demo need nothing - the key lives in the app's
      server-side secrets).
    - ``huggingface``: hosted model via HF Inference Providers (free token, but
      the free monthly credit is small and answers fail with 402 once it's gone).
    - ``openai``: OpenAI chat model (requires ``openai_api_key``).
    """
    if cfg.llm_backend == "openai":
        from langchain_openai import ChatOpenAI

        if not cfg.openai_api_key:
            raise ValueError(
                "llm_backend='openai' requires an OpenAI API key "
                "(set OPENAI_API_KEY or paste it in the UI sidebar)."
            )
        return ChatOpenAI(
            model=cfg.openai_chat_model,
            temperature=cfg.temperature,
            api_key=cfg.openai_api_key,
            max_tokens=cfg.max_new_tokens,
        )

    if cfg.llm_backend == "groq":
        from langchain_openai import ChatOpenAI

        if not cfg.groq_api_key:
            raise ValueError(
                "llm_backend='groq' requires a Groq API key. Create a free one at "
                "https://console.groq.com/keys and set GROQ_API_KEY."
            )
        return ChatOpenAI(
            model=cfg.groq_chat_model,
            temperature=cfg.temperature,
            api_key=cfg.groq_api_key,
            base_url=GROQ_BASE_URL,
            max_tokens=cfg.max_new_tokens,
            # gpt-oss reasons before answering and those tokens count against
            # max_tokens; extracting from retrieved context needs little of it.
            reasoning_effort="low" if cfg.groq_chat_model.startswith("openai/gpt-oss") else None,
        )

    if cfg.llm_backend == "huggingface":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        if not cfg.hf_token:
            raise ValueError(
                "llm_backend='huggingface' requires a HuggingFace token. "
                "Create a free one at https://huggingface.co/settings/tokens "
                "and set HF_TOKEN."
            )
        # ChatHuggingFace drives the provider's chat-completion API and expects
        # the underlying endpoint's task to be "text-generation" (it applies the
        # chat template itself). "conversational" is rejected by this version.
        endpoint = HuggingFaceEndpoint(
            repo_id=cfg.hf_chat_model,
            huggingfacehub_api_token=cfg.hf_token,
            task="text-generation",
            temperature=max(cfg.temperature, 0.01),  # some providers reject temp == 0
            max_new_tokens=cfg.max_new_tokens,
        )
        return ChatHuggingFace(llm=endpoint)

    raise ValueError(f"Unknown llm_backend: {cfg.llm_backend!r}")
