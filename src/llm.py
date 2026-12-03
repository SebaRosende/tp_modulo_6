"""LLM opcional (API compatible con OpenAI: OpenAI, Groq, etc.). Sin clave, el sistema usa la plantilla."""
import os

def disponible():
    return bool(os.getenv("LLM_API_KEY"))

def modelo_nombre():
    return os.getenv("LLM_MODEL", "gpt-4o-mini")

def invocar(prompt: str) -> str:
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(model=modelo_nombre(), api_key=os.getenv("LLM_API_KEY"),
                     base_url=os.getenv("LLM_BASE_URL") or None, temperature=0)
    return llm.invoke(prompt).content
