"""RAG sobre notas clínicas simuladas. La recuperación se RESTRINGE al paciente seleccionado (filtro por metadato
antes de puntuar). Backend por defecto: TF-IDF (sin dependencias ni claves); opcional: sentence-transformers."""
import os, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src import database
from src.config import MIN_NOTE_SCORE, TOP_K

# Términos de la condición objetivo (neumonía). Se calibró con eval/retrieval_gold.json: términos genéricos como
# 'tos' o 'fiebre' hacían puntuar notas de bronquitis o rinitis como si fueran antecedentes de neumonía.
CONSULTA_BASE = "neumonía infiltrado pulmonar antibiótico internación oxigenoterapia"

class NotasRetriever:
    def __init__(self, backend=None):
        self.df = database.list_notes().sort_values("nota_id").reset_index(drop=True)
        self.backend = backend or os.getenv("RETRIEVER", "tfidf")
        if self.backend == "st":
            from sentence_transformers import SentenceTransformer
            self.enc = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
            self.M = self.enc.encode(self.df["texto"].tolist(), normalize_embeddings=True)
        else:
            self.vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, sublinear_tf=True, ngram_range=(1, 2))
            self.M = self.vec.fit_transform(self.df["texto"])

    def buscar_detalle(self, paciente_id, consulta=CONSULTA_BASE, k=TOP_K, min_score=MIN_NOTE_SCORE):
        """Devuelve las notas recuperadas (top-k sobre el umbral), las descartadas (debajo del umbral o fuera del
        top-k) y cuántas notas tiene indexadas el paciente. Las descartadas se muestran al médico ("Cómo se generó")
        pero NUNCA se pasan al resumen: así ninguna afirmación puede apoyarse en una nota no recuperada."""
        idx = np.where(self.df["paciente_id"].values == paciente_id)[0]      # filtro por paciente ANTES de puntuar
        out = {"consulta": consulta, "umbral": min_score, "k": k, "indexadas": int(len(idx)),
               "filtro": f"paciente_id = {paciente_id}", "recuperadas": [], "descartadas": []}
        if len(idx) == 0:
            return out
        q = self.enc.encode([consulta], normalize_embeddings=True) if self.backend == "st" else self.vec.transform([consulta])
        sims = cosine_similarity(q, self.M[idx]).ravel()
        for rank, i in enumerate(np.argsort(-sims)):
            r = self.df.iloc[idx[i]]
            nota = {"nota_id": r["nota_id"], "paciente_id": paciente_id, "fecha": r["fecha"], "tipo": r["tipo"],
                    "texto": r["texto"], "score": float(sims[i])}
            (out["recuperadas"] if (rank < k and sims[i] >= min_score) else out["descartadas"]).append(nota)
        return out

    def buscar(self, paciente_id, consulta=CONSULTA_BASE, k=TOP_K, min_score=MIN_NOTE_SCORE):
        return self.buscar_detalle(paciente_id, consulta, k, min_score)["recuperadas"]
