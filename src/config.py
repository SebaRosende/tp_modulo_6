import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS, REPORTS = ROOT / "data", ROOT / "models", ROOT / "reports"
DB_PATH = Path(os.environ.get("PRECONSULTA_DB_PATH", str(DATA / "preconsulta.sqlite3")))

FEATURES = ["edad", "sexo_M", "temperatura", "spo2", "fr", "fc",
            "tos_productiva", "disnea", "dolor_pleuritico", "epoc"]
# Obligatorios: sin estos no se ejecuta el modelo (se piden al paciente).
REQUIRED = ["edad", "sexo", "temperatura", "spo2"]
# Mediciones caseras que el paciente puede no poder tomar (p. ej. contar el pulso): el modelo corre igual,
# se imputa la mediana de entrenamiento y el dato se informa como faltante.
MEASURED_OPTIONAL = ["fr", "fc"]
OPTIONAL = ["tos_productiva", "disnea", "dolor_pleuritico", "epoc"]       # "No sé" -> se imputa y se informa
# Datos declarados que NO entran al modelo pero sí al resumen para el profesional.
EXTRA = ["motivo", "fiebre", "medicacion", "alergias"]

LABELS = {"edad": "edad", "sexo": "sexo", "temperatura": "temperatura (°C)", "spo2": "saturación SpO₂ (%)",
          "fr": "frecuencia respiratoria", "fc": "frecuencia cardíaca", "tos_productiva": "tos productiva",
          "disnea": "disnea", "dolor_pleuritico": "dolor pleurítico", "epoc": "antecedente de EPOC",
          "alergias": "alergias a medicamentos"}
# Rangos plausibles de validación.
RANGES = {"edad": (0, 120), "temperatura": (34.0, 42.0), "spo2": (70, 100), "fr": (8, 60), "fc": (30, 220)}
UNITS = {"edad": "años", "temperatura": "°C", "spo2": "%", "fr": "rpm", "fc": "lpm"}

THRESHOLD = 0.5          # umbral de clasificación del modelo
MIN_NOTE_SCORE = 0.05    # umbral de evidencia: debajo de esto una nota no se considera pertinente
TOP_K = 3
SEED = 42
