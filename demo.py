"""Script con entradas preparadas (sin interfaz). Uso: python demo.py [--llm]"""
import json, sys
from dotenv import load_dotenv; load_dotenv()
from src import pipeline
from src.config import ROOT

usar_llm = "--llm" in sys.argv
for c in json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8")):
    print("=" * 100, f"\n{c['id']} · {c['descripcion']}\n" + "=" * 100)
    print(pipeline.run(c["paciente_id"], c["datos"], usar_llm=usar_llm)["respuesta"], "\n")
