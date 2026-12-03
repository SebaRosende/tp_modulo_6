"""Prepara todo desde cero: datos sintéticos -> modelo -> fairness. Uso: python setup_all.py"""
import runpy, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
for f in ("data/generate_data.py", "data/generate_notes.py"):
    runpy.run_path(f, run_name="__main__")
from src import database, fairness, ml
database.initialize()
ml.train(); fairness.analizar()
print("Listo: SQLite en data/, modelo en models/, métricas y fairness en reports/. Siguiente: streamlit run app.py  |  python demo.py")
