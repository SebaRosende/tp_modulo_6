"""Carga de skills: carpetas `skills/<nombre>/` con un `SKILL.md` (encabezado `---` con metadatos + instrucciones en
markdown) y recursos opcionales. El LLM del proyecto (OpenAI/Groq vía LangChain) no carga skills por sí mismo: la app
lee el archivo y pasa las instrucciones como mensaje de sistema. Así el formato se ajusta editando markdown, sin tocar
código, y los metadatos (secciones, límites de palabras) los usa también el verificador."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from src.config import ROOT

SKILLS = ROOT / "skills"


@dataclass(frozen=True)
class Skill:
    nombre: str
    descripcion: str
    version: str
    instrucciones: str
    carpeta: Path
    meta: dict = field(default_factory=dict)

    def recurso(self, archivo):
        return (self.carpeta / archivo).read_text(encoding="utf-8")


def cargar(nombre):
    carpeta = SKILLS / nombre
    texto = (carpeta / "SKILL.md").read_text(encoding="utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", texto, re.S)
    if not m:
        raise ValueError(f"{carpeta / 'SKILL.md'} no tiene encabezado --- con metadatos")
    meta = {}
    for linea in m.group(1).splitlines():
        if ":" in linea:
            clave, valor = linea.split(":", 1)
            meta[clave.strip()] = valor.strip()
    for clave in ("name", "description"):
        if not meta.get(clave):
            raise ValueError(f"La skill {nombre} no define '{clave}'")
    return Skill(nombre=meta["name"], descripcion=meta["description"], version=meta.get("version", "0"),
                 instrucciones=m.group(2).strip(), carpeta=carpeta, meta=meta)
