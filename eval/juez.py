"""Modelo juez para DeepEval, separado del generador (riesgo de autopreferencia, Clase 5):
- JUDGE_API_KEY  (obligatoria; puede ser otra cuenta del mismo proveedor)
- JUDGE_MODEL    (por defecto qwen/qwen3.8-27b: otra familia que el generador gpt-oss)
- JUDGE_BASE_URL (por defecto LLM_BASE_URL; Groq: https://api.groq.com/openai/v1)
Temperatura 0 y reintentos con espera ante límites de uso (429) del plan gratuito."""
import os
import re

from deepeval.models import DeepEvalBaseLLM

_THINK = re.compile(r"<think>.*?</think>", re.S)


def configurado():
    return bool(os.getenv("JUDGE_API_KEY"))


def nombre_modelo():
    return os.getenv("JUDGE_MODEL", "qwen/qwen3.8-27b")


class JuezLLM(DeepEvalBaseLLM):
    def __init__(self):
        super().__init__(nombre_modelo())

    def load_model(self):
        from langchain_openai import ChatOpenAI
        # max_tokens acotado: el plan gratuito de Groq limita los tokens de SALIDA por minuto (OTPM) y rechaza un
        # pedido cuya salida esperada supere ese límite. reasoning_effort="none" apaga el razonamiento visible de
        # Qwen3, que consume tokens de salida sin aportar al JSON que DeepEval necesita.
        extra = {"reasoning_effort": os.getenv("JUDGE_REASONING_EFFORT", "none")} \
            if os.getenv("JUDGE_REASONING_EFFORT", "none") != "omitir" else {}
        return ChatOpenAI(model=nombre_modelo(), api_key=os.getenv("JUDGE_API_KEY"),
                          base_url=os.getenv("JUDGE_BASE_URL") or os.getenv("LLM_BASE_URL") or None,
                          temperature=0, max_retries=8, timeout=180,
                          max_tokens=int(os.getenv("JUDGE_MAX_TOKENS", "900")), extra_body=extra or None)

    @staticmethod
    def _limpiar(texto):
        # Los modelos con razonamiento visible (p. ej. Qwen3) pueden anteponer <think>…</think> a la respuesta JSON.
        return _THINK.sub("", texto or "").strip()

    def generate(self, prompt: str) -> str:
        return self._limpiar(self.model.invoke(prompt).content)

    async def a_generate(self, prompt: str) -> str:
        return self._limpiar((await self.model.ainvoke(prompt)).content)

    def get_model_name(self):
        return nombre_modelo()
