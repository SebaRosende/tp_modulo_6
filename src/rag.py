"""RAG sobre notas clínicas simuladas, expuesto como una tool de recuperación por paciente.

Cada llamada hace tres pasos:
1. Consulta SQL parametrizada que trae ÚNICAMENTE las notas del paciente (`WHERE paciente_id = ?`): las notas de otros
   pacientes nunca salen de la base.
2. Indexa solo esas notas (TF-IDF por defecto; opcional, embeddings con `RETRIEVER=st`).
3. Ejecuta la consulta fija de neumonía sobre ese índice y aplica top-k y umbral de evidencia.

El índice se arma en tiempo de consulta, así que una nota recién guardada (p. ej. la nota LLM de una consulta finalizada)
se recupera en la consulta siguiente sin reconstruir nada. La indexación por lotes queda como alternativa (docs/informe.md).
"""
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import database
from src.config import MIN_NOTE_SCORE, TOP_K

# Términos de la condición objetivo (neumonía). Se calibró con eval/retrieval_gold.json: términos genéricos como
# 'tos' o 'fiebre' hacían puntuar notas de bronquitis o rinitis como si fueran antecedentes de neumonía.
CONSULTA_BASE = "neumonía infiltrado pulmonar antibiótico internación oxigenoterapia"
FILTRO_SQL = "SELECT … FROM clinical_notes WHERE paciente_id = ?"

_ENCODER = None


def _encoder():
    """El modelo de embeddings se carga una sola vez por proceso; lo que se recalcula por consulta es el índice."""
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _ENCODER


def _puntuar(textos, consulta, backend):
    """Paso 2 y 3: indexa los textos del paciente y devuelve la similitud coseno de cada uno con la consulta."""
    if backend == "st":
        enc = _encoder()
        M = enc.encode(textos, normalize_embeddings=True)
        q = enc.encode([consulta], normalize_embeddings=True)
    else:
        vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, sublinear_tf=True, ngram_range=(1, 2))
        try:
            M = vec.fit_transform(textos)
        except ValueError:  # vocabulario vacío: ninguna nota tiene términos indexables
            return np.zeros(len(textos))
        q = vec.transform([consulta])
    return cosine_similarity(q, M).ravel()


def recuperar_notas_paciente(paciente_id, consulta=CONSULTA_BASE, k=TOP_K, min_score=MIN_NOTE_SCORE, backend=None):
    """Tool de recuperación. Devuelve las notas recuperadas (top-k sobre el umbral), las descartadas (debajo del umbral o
    fuera del top-k) y cuántas notas del paciente se indexaron. Las descartadas se muestran al médico ("Cómo se generó")
    pero NUNCA se pasan al resumen: así ninguna afirmación puede apoyarse en una nota no recuperada."""
    backend = backend or os.getenv("RETRIEVER", "tfidf")
    # 1) SQL: solo las notas de este paciente. Orden por nota_id para que los empates sean deterministas.
    notas = database.list_notes(paciente_id).sort_values("nota_id").reset_index(drop=True)
    out = {"consulta": consulta, "umbral": min_score, "k": k, "indexadas": int(len(notas)), "backend": backend,
           "filtro": f"{FILTRO_SQL} [{paciente_id}]", "recuperadas": [], "descartadas": []}
    if notas.empty:
        return out
    sims = _puntuar(notas["texto"].tolist(), consulta, backend)  # 2) índice del paciente + 3) consulta fija
    for rank, i in enumerate(np.argsort(-sims, kind="stable")):
        r = notas.iloc[i]
        nota = {"nota_id": r["nota_id"], "paciente_id": paciente_id, "fecha": r["fecha"], "tipo": r["tipo"],
                "texto": r["texto"], "score": float(sims[i])}
        (out["recuperadas"] if (rank < k and sims[i] >= min_score) else out["descartadas"]).append(nota)
    return out


class NotasRetriever:
    """Envoltorio con el backend fijado al construirlo. No guarda índice: cada búsqueda consulta la base."""

    def __init__(self, backend=None):
        self.backend = backend or os.getenv("RETRIEVER", "tfidf")

    def buscar_detalle(self, paciente_id, consulta=CONSULTA_BASE, k=TOP_K, min_score=MIN_NOTE_SCORE):
        return recuperar_notas_paciente(paciente_id, consulta, k, min_score, self.backend)

    def buscar(self, paciente_id, consulta=CONSULTA_BASE, k=TOP_K, min_score=MIN_NOTE_SCORE):
        return self.buscar_detalle(paciente_id, consulta, k, min_score)["recuperadas"]


def como_tool_langchain():
    """La misma tool como StructuredTool de LangChain, para enlazarla a un LLM (`llm.bind_tools([...])`). Solo expone
    `paciente_id`: la consulta, el top-k y el umbral quedan fijos para que el agente no pueda ampliar la búsqueda."""
    from langchain_core.tools import StructuredTool

    def buscar_antecedentes_neumonia(paciente_id: str) -> dict:
        """Busca antecedentes de neumonía en el historial clínico de UN paciente y devuelve las notas pertinentes."""
        r = recuperar_notas_paciente(paciente_id)
        return {"paciente_id": paciente_id, "indexadas": r["indexadas"],
                "notas": [{k: n[k] for k in ("nota_id", "fecha", "tipo", "texto", "score")} for n in r["recuperadas"]]}

    return StructuredTool.from_function(buscar_antecedentes_neumonia)
