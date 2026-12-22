"""Ferramentas comuns: configuração, caminhos, tabela única de resultados e registro."""
import csv
import zlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parents[2]          # pasta "Avaliação Topicos de IA"

# PROJ/GDAL do ambiente conda mesmo quando o ambiente não está ativado
_proj = Path(sys.prefix) / "share" / "proj"
if _proj.is_dir():
    os.environ.setdefault("PROJ_DATA", str(_proj))
    os.environ.setdefault("PROJ_LIB", str(_proj))

NOMES_EN = {
    "VUL_IRIRI": "Iriri Group volcanics",
    "VUL_SOBREIRO": "Sobreiro Fm. volcanics",
    "GRAN_TIPO_A": "A-type granites (PP3)",
    "GRANITOIDES_PP": "Paleoproterozoic granitoids",
    "COB_SILICICLASTICA": "Siliciclastic cover (PP)",
    "METASSED_PP": "Paleoproterozoic metasediments",
    "EMBASAMENTO_ARQ": "Archean basement",
    "AQUIRI": "Aquiri Group",
    "SUPRACRUSTAIS_ARQ": "Archean supracrustals",
}
NOMES_PT = {
    "VUL_IRIRI": "Vulcânicas do Grupo Iriri",
    "VUL_SOBREIRO": "Vulcânicas da Fm. Sobreiro",
    "GRAN_TIPO_A": "Granitos tipo A (PP3)",
    "GRANITOIDES_PP": "Granitoides paleoproterozoicos",
    "COB_SILICICLASTICA": "Cobertura siliciclástica (PP)",
    "METASSED_PP": "Metassedimentares paleoproterozoicas",
    "EMBASAMENTO_ARQ": "Embasamento arqueano",
    "AQUIRI": "Grupo Aquiri",
    "SUPRACRUSTAIS_ARQ": "Supracrustais arqueanas",
}
# Paul Tol "muted": 9 cores seguras para daltônicos
PALETA = ["#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE", "#882255", "#44AA99", "#999933", "#AA4499"]


def carregar_config(caminho=None):
    caminho = Path(caminho) if caminho else RAIZ / "pipeline" / "config.yaml"
    cfg = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    for k, v in cfg["caminhos"].items():
        cfg["caminhos"][k] = RAIZ / v
    cfg["caminhos"]["resultados"].mkdir(parents=True, exist_ok=True)
    cfg["caminhos"]["cache"].mkdir(parents=True, exist_ok=True)
    (cfg["caminhos"]["resultados"] / "figuras").mkdir(exist_ok=True)
    return cfg


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def salvar_texto(cfg, nome, linhas):
    arq = cfg["caminhos"]["resultados"] / nome
    arq.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    log(f"gravado {arq.relative_to(RAIZ)}")


CAMPOS_TABELA = ["etapa", "modelo", "bloco_km", "fold", "metrica", "classe", "valor", "obs"]


def registrar(cfg, linhas, etapa=None, modelo=None, bloco_km=None):
    """Acrescenta linhas à tabela única resultados/tabela_resultados.csv, substituindo
    as linhas anteriores da mesma (etapa, modelo, bloco_km) para que reexecuções não dupliquem."""
    arq = cfg["caminhos"]["resultados"] / "tabela_resultados.csv"
    antigas = []
    if arq.is_file():
        with arq.open(encoding="utf-8") as f:
            antigas = list(csv.DictReader(f))
    if etapa is not None:
        def _mesma(r):
            return (r["etapa"] == str(etapa) and (modelo is None or r["modelo"] == str(modelo))
                    and (bloco_km is None or r["bloco_km"] == str(bloco_km)))
        antigas = [r for r in antigas if not _mesma(r)]
    with arq.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS_TABELA)
        w.writeheader()
        for r in antigas:
            w.writerow(r)
        for r in linhas:
            r = {k: r.get(k, "") for k in CAMPOS_TABELA}
            if isinstance(r["valor"], float):
                r["valor"] = f"{r['valor']:.6g}"
            w.writerow({k: str(v) for k, v in r.items()})


def subamostrar(indices, n_max, rng):
    if n_max is None or len(indices) <= n_max:
        return np.asarray(indices)
    return np.sort(rng.choice(indices, size=n_max, replace=False))


def rng_para(cfg, *chaves):
    """Gerador determinístico por (semente, chaves): mesma amostra de treino em todas as etapas."""
    s = [int(cfg["semente"])] + [zlib.crc32(str(c).encode()) if not isinstance(c, (int, np.integer)) else int(c) for c in chaves]
    return np.random.default_rng(s)
