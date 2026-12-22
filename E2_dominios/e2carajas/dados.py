# ──────────────────────────────────────────────────────────────────────
# dados.py · LEITURA DA GRADE E ESCOLHA DAS CÉLULAS
# PROPÓSITO : Lê a grade de 125 m (área de estudo, atributos tratados, Bouguer residual e rótulos)
#             e define quais células entram no E2.
# FINALIDADE: Garantir que o E2 use exatamente a mesma grade, a mesma área e as mesmas células do E1.
# AÇÃO      : Nada a ajustar aqui. Quem chama é o notebook 01 (e o 03, para os mapas).
# ──────────────────────────────────────────────────────────────────────
import numpy as np

from . import config as cfg


def le_npz(nome):
    """Abre um .npz da pasta de dados com uma mensagem clara se ele não estiver lá."""
    arq = cfg.PASTA_DADOS / nome
    if not arq.exists():
        raise FileNotFoundError(f"Não achei {arq}. Veja dados/LEIAME.md (de onde vêm os arquivos e como conferir o SHA-256).")
    return np.load(arq, allow_pickle=False)


def carrega_grade():
    """Grade regular de 125 m em SIRGAS 2000 / UTM 22S (EPSG:31982). Linha 0 = sul (origin='lower' nos mapas)."""
    a = le_npz("area_estudo.npz")
    G = dict(x0=float(a["x0"]), y0=float(a["y0"]), dx=float(a["celula"]), nx=int(a["nx"]), ny=int(a["ny"]),
             area=a["area"].astype(bool), crs=str(a["crs"]))
    G["extent_km"] = (G["x0"] / 1e3, (G["x0"] + G["nx"] * G["dx"]) / 1e3,
                      G["y0"] / 1e3, (G["y0"] + G["ny"] * G["dx"]) / 1e3)
    return G


def grades_celula():
    """Dicionário nome → grade float32 dos 8 atributos da célula, com log10 no sinal analítico.

    Os atributos já vêm tratados do E1 (Notebook 1, etapa 4c): picos espaciais trocados pela mediana dos
    vizinhos e extremos globais limitados (winsorização com 6 × MAD). Nenhuma célula foi apagada.
    O BOUGRES é a Bouguer menos a tendência regional (gaussiana de σ = 20 km)."""
    at = le_npz("atributos_tratados_125m.npz")
    br = le_npz("bouguer_residual_125m.npz")
    out = {}
    for nome in cfg.ATRIB_CELULA:
        if nome == "BOUGRES":
            g = br[f"BOUGRES_s{cfg.SIGMA_BOUGUER_RESIDUAL_KM}"].astype(np.float32)
        else:
            g = at[nome].astype(np.float32)
        if nome in cfg.ATRIB_LOG10:
            g = np.where(np.isfinite(g), np.log10(np.maximum(g, 1e-6)), np.nan).astype(np.float32)
        out[nome] = g
    return out


def celulas_validas(G=None, gc=None):
    """Índices (na grade achatada) das células que entram no E2, e os rótulos delas.

    Entram só as células com MEDIDA DIRETA do aerolevantamento (a linha de voo passou por elas),
    dentro da área, com rótulo de uma das 9 classes e com os 8 atributos válidos.
    As células interpoladas entre linhas ficam de fora (ver docs/DECISOES.md, item 1)."""
    G = G or carrega_grade()
    gc = gc or grades_celula()
    rot = le_npz("rotulos_125m.npz")["rotulos"].astype(np.int16)
    rot = np.where(G["area"], rot, -1)
    medido = le_npz("atributos_tratados_125m.npz")["medido"].astype(bool)
    finito = np.ones_like(medido)
    for g in gc.values():
        finito &= np.isfinite(g)
    valido = G["area"] & (rot >= 0) & finito & medido
    idx = np.flatnonzero(valido.ravel())
    return dict(idx=idx, y=rot.ravel()[idx].astype(np.int64), rotulos=rot, medido=medido, valido=valido)


def para_grade(valores, idx, ny, nx, vazio=-1, dtype=np.int16):
    """Coloca um vetor (um valor por célula válida) de volta na grade ny × nx."""
    g = np.full(ny * nx, vazio, dtype=dtype)
    g[idx] = valores
    return g.reshape(ny, nx)
