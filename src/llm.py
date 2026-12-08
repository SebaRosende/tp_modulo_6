"""LLM compatible con OpenAI/Groq: resumen de preconsulta, agente con tools y textos con skills (nota, historia)."""
import os


def disponible():
    return bool(os.getenv("LLM_API_KEY"))

def modelo_nombre():
    return os.getenv("LLM_MODEL", "gpt-4o-mini")

def _chat():
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=modelo_nombre(), api_key=os.getenv("LLM_API_KEY"),
                      base_url=os.getenv("LLM_BASE_URL") or None, temperature=0)

def invocar(prompt: str, sistema: str | None = None) -> str:
    """`sistema` (opcional) va como mensaje de sistema; así se pasan las instrucciones de una skill."""
    return _chat().invoke([("system", sistema), ("human", prompt)] if sistema else prompt).content

def chat_con_tools(tools):
    """Modelo con tools enlazadas (`bind_tools`): el LLM decide cuáles llamar. Lo usa el agente (`src/agente.py`)."""
    return _chat().bind_tools(tools)

