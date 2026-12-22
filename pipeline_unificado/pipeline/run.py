"""Pipeline único (Carajás): executa as etapas escolhidas.

Exemplos (a partir da pasta "Avaliação Topicos de IA"):
    python pipeline/run.py --etapas 01 02 03
    python pipeline/run.py --etapas 04 05 --modelos RF XGB RF_XY VIZINHO --blocos 20 60
    python pipeline/run.py --etapas 04b 05 --modelos XGB RF --blocos 20
    python pipeline/run.py --etapas 06 07 08 09
    python pipeline/run.py --etapas 10 11 12 04c 13 05 09          # componentes do enunciado do bloco E
    python pipeline/run.py --etapas 04c --blocos 20 --set modelos.CNN.patch=63 modelos.CNN.n_treino=100000
    python pipeline/run.py --tudo
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from carajas.util import carregar_config, log  # noqa: E402

TODOS_MODELOS = ["RF", "XGB", "LOGIT", "RF_XY", "VIZINHO", "XGB_GEO_XY", "RF_aj", "XGB_aj", "XGB_GMM", "XGB_ENS", "CNN", "CNN_XGB"]
ETAPAS = ["01", "02", "03", "04", "04b", "04c", "05", "06", "07", "08", "10", "11", "12", "13", "05", "09"]


def aplicar_set(cfg, pares):
    """--set a.b.c=valor (valor lido como YAML: números, listas, null, true/false)."""
    import yaml
    for par in pares or []:
        chave, valor = par.split("=", 1)
        d = cfg
        partes = chave.split(".")
        for p in partes[:-1]:
            d = d[p]
        d[partes[-1]] = yaml.safe_load(valor)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--etapas", nargs="+", default=[])
    ap.add_argument("--tudo", action="store_true", help=" ".join(ETAPAS) + " com a configuração padrão")
    ap.add_argument("--set", nargs="+", default=None, help="sobrepõe valores do config.yaml, ex.: modelos.CNN.patch=63")
    ap.add_argument("--modelos", nargs="+", default=["RF", "XGB", "RF_XY", "VIZINHO"])
    ap.add_argument("--blocos", nargs="+", type=int, default=None)
    a = ap.parse_args()
    cfg = carregar_config(a.config)
    aplicar_set(cfg, a.set)
    blocos = a.blocos or cfg["particao"]["blocos_km"]
    etapas = ETAPAS if a.tudo else a.etapas
    for e in etapas:
        t0 = time.time()
        log(f"===== etapa {e} =====")
        if e == "01":
            from carajas.dados import etapa01
            etapa01(cfg)
        elif e == "02":
            from carajas.atributos import etapa02
            etapa02(cfg)
        elif e == "03":
            from carajas.particao import etapa03
            etapa03(cfg, cfg["particao"]["blocos_km"])
        elif e == "04":
            from carajas.modelos import etapa04
            etapa04(cfg, [m for m in a.modelos if not m.endswith("_aj") and m != "CNN"], blocos)
        elif e == "04c":
            from carajas.cnn import etapa04_cnn
            for b in (a.blocos or [cfg["mapa"]["bloco_km"]]):
                etapa04_cnn(cfg, b)
        elif e == "04b":
            from carajas.ajuste import etapa04b
            etapa04b(cfg, [m.replace("_aj", "") for m in a.modelos if m.replace("_aj", "") in ("XGB", "RF")], blocos)
        elif e == "05":
            from carajas.avaliacao import etapa05
            etapa05(cfg, TODOS_MODELOS, cfg["particao"]["blocos_km"])
        elif e == "06":
            from carajas.calibracao import etapa06
            etapa06(cfg, cfg["mapa"]["modelo"], [cfg["mapa"]["bloco_km"]])
        elif e == "07":
            from carajas.mapa import etapa07
            etapa07(cfg)
        elif e == "08":
            from carajas.nao_supervisionado import etapa08
            etapa08(cfg)
        elif e == "10":
            from carajas.aleatoria import etapa10
            etapa10(cfg, cfg["aleatoria"]["modelos"])
        elif e == "11":
            from carajas.shap_classe import etapa11
            etapa11(cfg, cfg["shap"]["bloco_km"], cfg["shap"]["n_explicar"])
        elif e == "12":
            from carajas.dominios_e2 import etapa12
            etapa12(cfg, a.blocos or cfg["dominios_e2"]["blocos_km"])
        elif e == "13":
            from carajas.incerteza import etapa13
            etapa13(cfg, cfg["incerteza"]["bloco_km"], cfg["incerteza"]["n_membros"])
        elif e == "09":
            from carajas.figuras import etapa09
            etapa09(cfg)
        else:
            raise SystemExit(f"etapa desconhecida: {e}")
        log(f"etapa {e} concluída em {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
