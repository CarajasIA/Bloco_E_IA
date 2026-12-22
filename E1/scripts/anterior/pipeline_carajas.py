#!/usr/bin/env python3
"""
PIPELINE E1 - Mapeamento litológico preditivo em Carajás (PPGGF0123 - 2026.2)
==============================================================================

Programa único do projeto. Cada ETAPA é uma função independente, executada
pelo nome na linha de comando:

    python pipeline_carajas.py                 -> mostra a lista de etapas
    python pipeline_carajas.py auditoria       -> roda uma etapa
    python pipeline_carajas.py grade geologia  -> roda várias, em sequência
    python pipeline_carajas.py todas           -> roda todas, na ordem

ETAPAS (na ordem lógica do trabalho)
    1. auditoria  : confere se Mag e Gama estão corretamente associadas (fiducial)
    2. espacial   : extensão da área, espaçamentos, direção das linhas, mapa de voo
    3. qualidade  : perfil das colunas gama/mag e teste MAGIGRF = MAGMIC - IGRF
    4. grade      : grade comum de 125 m (K, eU, eTh, contagem total, MAGIGRF)
    5. atributos  : ASA e inclinação (Tilt) derivados do campo magnético
    6. geologia   : resumo das unidades do mapa geológico por área
    7. rotulos    : classes litológicas rasterizadas na mesma grade
    8. exploratoria: estatísticas por classe, correlações, PCA e K-means
    9. baseline   : Random Forest e regressão logística, validação por blocos
                    espaciais x divisão aleatória (F1 macro, acurácia balanceada)
    10. dobras    : exporta a partição em blocos espaciais (arquivo para o grupo)

ORGANIZAÇÃO DAS PASTAS (tudo ao lado deste arquivo)
    pipeline_carajas.py
    baixar_geologia.py          (download; fica separado)
    confirmar_crs.py            (verificação do CRS; fica separado)
    entradas/                   1125_GamaLine.XYZ  1125_MagLine.XYZ
    geologia/                   mapa geológico baixado (GeoJSON)
    grade/                      grades e rótulos (.npz)
    resultados/                 relatórios (.txt/.csv) e figuras (.png)

COMO ESTE ARQUIVO ESTÁ ORGANIZADO
    0. Configuração   : todos os parâmetros ficam aqui, no topo
    1. Ferramentas    : funções usadas por várias etapas (leitura de XYZ etc.)
    2. Etapas 1 a 10  : uma seção por etapa
    3. Principal      : lê a linha de comando e chama as etapas

Bibliotecas: numpy (sempre); matplotlib (figuras); scipy (etapas 4, 5 e 9);
geopandas (etapas 6 e 7); rasterio (etapa 7); scikit-learn (etapas 8 e 9).
"""

from __future__ import annotations

import csv
import heapq
import importlib
import itertools
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np


# ======================================================================
# 0. CONFIGURAÇÃO
# ======================================================================

# --- Pastas e arquivos ------------------------------------------------
BASE = Path(__file__).resolve().parents[2]   # raiz do projeto (E1/); o programa está em E1/scripts/anterior/
PASTA_ENTRADAS = BASE / "entradas"
PASTA_RESULTADOS = BASE / "resultados" / "anterior"
PASTA_GRADE = BASE / "grade"
PASTA_GEOLOGIA = BASE / "geologia"

ARQ_GAMA = PASTA_ENTRADAS / "1125_GamaLine.XYZ"
ARQ_MAG = PASTA_ENTRADAS / "1125_MagLine.XYZ"
ARQ_GEOLOGIA = PASTA_GEOLOGIA / "para_1M_recorte.geojson"

# --- Sistema de coordenadas (confirmado por confirmar_crs.py: UTM 22S) -
CRS_PROJETO = "EPSG:31982"      # SIRGAS 2000 / UTM zona 22S

# --- Leitura de arquivos XYZ -----------------------------------------
BUFFER_LEITURA = 1 << 20        # 1 MiB
CARACTERES_DADO = "0123456789-+."   # uma linha de dados começa por um destes
DUMMIES = (-9999.0, -999.0, -99999.0, 9999.0, 99999.0)

# --- Etapa 1: auditoria ----------------------------------------------
N_MAIORES_ERROS = 20
TOL_FIDUCIAL_INTEIRO = 1e-6     # |fid - round(fid)| para considerar inteiro
CASAS_FIDUCIAL = 4              # arredondamento da chave de pareamento
TOL_COORD_DUPLICATA = 1e-3      # distância p/ duas duplicatas serem "idênticas"
LIMIARES_ERRO = (1.0, 10.0, 100.0, 1000.0)
REFERENCIA = {                  # números da análise anterior (conferência)
    "Registros gama": 2_728_501,
    "Registros magnéticos com fiducial inteiro": 2_731_713,
    "Duplicatas magnéticas": 4_390,
    "Fiduciais magnéticos únicos": 2_727_323,
    "Fiduciais gama sem correspondência": 1_178,
}

# --- Etapa 2: espacial -----------------------------------------------
PASSO_MAPA = 50                 # 1 ponto a cada 50 vai para o mapa de voo

# --- Etapa 3: qualidade (número = coluna, contando de 1) -------------
COLS_GAMA_QUALIDADE = {"CTCOR": 16, "KCOR": 17, "UCOR": 18, "THCOR": 19,
                       "Kperc": 21, "eU": 22, "eTh": 23}
COLS_MAG_QUALIDADE = {"IGRF": 12, "MAGBASE": 13, "MAGBRU": 14, "MAGCOM": 15,
                      "MAGCOR": 16, "MAGIGRF": 17, "MAGMIC": 18, "MAGNIV": 19}
PASSO_QUALIDADE_GAMA = 1        # todos os registros
PASSO_QUALIDADE_MAG = 10        # 1 a cada 10 registros

# --- Etapa 4: grade comum --------------------------------------------
DX = 125.0                      # célula = 1/4 do espaçamento de 500 m (SGB)
XMIN, XMAX = 277882.96, 500497.84   # extensão medida na etapa 'espacial'
YMIN, YMAX = 8946883.70, 9394833.70
MAX_VAZIO = 12                  # lacuna (em células) acima da qual não interpola
METODO_INTERP = {"gama": "linear", "mag": "akima"}   # interpolação entre linhas
VARS_GAMA = {"Kperc": 21, "eU": 22, "eTh": 23, "CTCOR": 16}
VARS_MAG = {"MAGIGRF": 17}
UNIDADES = {"Kperc": "%", "eU": "ppm", "eTh": "ppm", "CTCOR": "cps",
            "MAGIGRF": "nT"}

# Origem e tamanho da grade (derivados; não precisa mexer)
X0 = math.floor(XMIN / DX) * DX
Y0 = math.floor(YMIN / DX) * DX
NX = int(math.ceil((XMAX - X0) / DX))
NY = int(math.ceil((YMAX - Y0) / DX))
X1 = X0 + NX * DX
Y1 = Y0 + NY * DX

# --- Etapa 5: atributos magnéticos derivados --------------------------
SUAVIZACAO_M = 250.0            # filtro gaussiano (desvio-padrão, m) antes das derivadas
SUAVIZACAO_ISA_M = 250.0        # idem, na 2ª passagem (derivadas do ASA)
PAD_CELULAS = 128               # bordas refletidas para a FFT (evita efeito de borda)
DILATACAO_MASCARA = 6           # células ao redor de lacunas marcadas como inválidas

# --- Etapa 7: classes litológicas (proposta v1) ----------------------
# A ordem define o código (0, 1, 2, ...). Edite aqui para mudar agrupamentos.
CLASSES = {
    "VUL_IRIRI": ["PP3_alfa_i"],
    "VUL_SOBREIRO": ["PP3_alfa_so"],
    "GRAN_TIPO_A": ["PP3_gamma_2i", "PP3_gamma_vg", "PP3_gamma_vgsj",
                    "PP3_gamma_j", "PP3_gamma_vgav", "PP3_gamma_jgr",
                    "PP3_gamma_an", "PP3_gamma_sg", "PP3_gamma_vgbj",
                    "PP3_gamma_vgvg"],
    "GRANITOIDES_PP": ["PP3_gamma_1i", "PP2_gamma_dz", "PP2bj"],
    "COB_SILICICLASTICA": ["PP3t", "PP23go", "PP3cq"],
    "METASSED_PP": ["PP12rn", "PP12mu", "PP12to", "PP1ff"],
    "EMBASAMENTO_ARQ": ["A3xi", "A3s", "A3ca", "A3av", "A3_gamma_rm",
                        "A3_gamma_mo", "A3_gamma_xg", "A3cal",
                        "A4_gamma_2pq"],
    "AQUIRI": ["A4aq"],
    "SUPRACRUSTAIS_ARQ": ["A4sf", "A4pp", "A4ss", "A3tm", "A3sa", "A3gr"],
}


# --- Etapas 8 e 9: exploratória e baseline ----------------------------
FEATURES = ["Kperc", "eU", "eTh", "CTCOR", "MAGIGRF", "ASA", "TILT"]
N_EXPLORATORIA = 200_000        # amostra para estatísticas, PCA e K-means
WINSORIZAR_PCT = (1, 99)        # recorte de extremos (percentis) antes de PCA/K-means
BLOCO_KM = 20.0                 # lado dos blocos espaciais (km)
N_DOBRAS = 5                    # número de dobras da validação cruzada
BUFFER_KM = 2.0                 # faixa do treino excluída ao redor do bloco de teste
N_TREINO_MAX = 100_000          # amostra de treino por dobra
N_TESTE_MAX = 300_000           # amostra de teste por dobra
N_ARVORES = 150
MODELOS = ("RF", "LOGIT")       # Random Forest e regressão logística (referência)
SEMENTE = 42


# ======================================================================
# 1. FERRAMENTAS COMPARTILHADAS
# ======================================================================

def titulo(texto):
    print("\n" + "=" * 72 + f"\n{texto}\n" + "=" * 72)


def checar_entradas(*arquivos):
    """Para o programa com uma mensagem clara se faltar algum arquivo."""
    for arq in arquivos:
        if not Path(arq).is_file():
            sys.exit(f"ERRO: arquivo não encontrado: {arq}")


def importar(modulo, dica):
    """Importa uma biblioteca; se faltar, explica como instalar."""
    try:
        return importlib.import_module(modulo)
    except ImportError:
        sys.exit(f"ERRO: falta a biblioteca '{modulo}'. Instale com:\n  {dica}")


def obter_pyplot():
    """Devolve o matplotlib.pyplot, ou None (sem erro) se não estiver instalado."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("matplotlib não instalado: figuras não geradas "
              "(conda install -c conda-forge matplotlib).")
        return None


def salvar_relatorio(nome_arquivo, linhas):
    """Grava o relatório em resultados/ e também o mostra na tela."""
    texto = "\n".join(linhas) + "\n"
    caminho = PASTA_RESULTADOS / nome_arquivo
    caminho.write_text(texto, encoding="utf-8")
    print(texto)
    print(f"Relatório salvo em: {caminho}")


def cabecalho(caminho, max_linhas=80):
    """Texto antes da primeira linha de dados (pode trazer o CRS)."""
    saida = []
    with caminho.open("r", errors="replace") as f:
        for t in f:
            t = t.rstrip("\n")
            if t.strip() and t.strip()[0] in CARACTERES_DADO:
                break
            saida.append(t[:200])
            if len(saida) >= max_linhas:
                break
    return saida


def ler_xyz(caminho):
    """
    Leitor básico dos arquivos XYZ, linha a linha (nunca carrega o arquivo todo).

    Gera tuplas (tipo, valor, numero_da_linha):
        ("flight", "15", n)         cabeçalho de voo
        ("line",   "10010", n)      cabeçalho de linha de voo
        ("dado",   "texto...", n)   linha de dados (texto bruto, sem espaços nas pontas)
    Comentários e linhas em branco são ignorados.
    """
    with caminho.open("r", errors="replace", buffering=BUFFER_LEITURA) as f:
        for n, bruto in enumerate(f, start=1):
            t = bruto.strip()
            if not t:
                continue
            if t[0] in CARACTERES_DADO:
                yield "dado", t, n
                continue
            partes = t.lstrip("/ \t").split()
            if not partes:
                continue
            rotulo = partes[0].lower().rstrip(":")
            if rotulo in ("flight", "line"):
                yield rotulo, (partes[1] if len(partes) > 1 else "?"), n


@dataclass
class Bloco:
    """Uma linha de voo: registros (fiducial, x, y, nº da linha no arquivo)."""
    voo: str
    linha: str
    registros: list
    n_lidos: int = 0
    n_invalidos: int = 0
    n_nao_inteiros: int = 0


def iterar_blocos(caminho, apenas_inteiros):
    """Gera um Bloco por linha de voo. Só X, Y e FIDUCIAL são convertidos."""
    voo = linha = None
    regs = []
    n_lidos = n_inv = n_ni = 0

    for tipo, valor, n in ler_xyz(caminho):
        if tipo == "dado":
            if linha is None:
                continue
            c = valor.split(None, 3)
            try:
                x, y, fid = float(c[0]), float(c[1]), float(c[2])
            except (ValueError, IndexError):
                n_inv += 1
                continue
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(fid)):
                n_inv += 1
                continue
            n_lidos += 1
            if apenas_inteiros and abs(fid - round(fid)) > TOL_FIDUCIAL_INTEIRO:
                n_ni += 1
                continue
            regs.append((fid, x, y, n))
            continue

        # Cabeçalho (Flight ou Line): fecha o bloco anterior
        if linha is not None:
            yield Bloco(voo, linha, regs, n_lidos, n_inv, n_ni)
            linha = None
            regs = []
            n_lidos = n_inv = n_ni = 0
        if tipo == "flight":
            voo = valor
        else:
            linha = valor

    if linha is not None:
        yield Bloco(voo, linha, regs, n_lidos, n_inv, n_ni)


def chave_fiducial(fid):
    return round(fid, CASAS_FIDUCIAL)


def ler_colunas(caminho, colunas, passo, so_inteiros=False):
    """
    Lê as colunas pedidas (números contando de 1) de X, Y e dos dados.
    Devolve um array (n_registros, 2 + len(colunas)) com X, Y e as colunas.
    'passo' lê 1 registro a cada 'passo' (amostragem uniforme).
    """
    max_split = max(colunas)
    blocos, buf = [], []
    n_dados = n_nao_num = 0
    for tipo, texto, _n in ler_xyz(caminho):
        if tipo != "dado":
            continue
        n_dados += 1
        if n_dados % passo:
            continue
        if so_inteiros:
            c3 = texto.split(None, 3)
            try:
                fid = float(c3[2])
            except (ValueError, IndexError):
                continue
            if abs(fid - round(fid)) > TOL_FIDUCIAL_INTEIRO:
                continue
        c = texto.split(None, max_split)
        try:
            buf.append([float(c[0]), float(c[1])] + [float(c[i - 1]) for i in colunas])
        except (ValueError, IndexError):
            n_nao_num += 1
            continue
        if len(buf) >= 200_000:
            blocos.append(np.array(buf))
            buf = []
    if buf:
        blocos.append(np.array(buf))
    arr = np.concatenate(blocos) if blocos else np.empty((0, 2 + len(colunas)))
    return arr, n_dados, n_nao_num


# ======================================================================
# ETAPA 1 - AUDITORIA DA INTEGRAÇÃO MAG x GAMA
# ----------------------------------------------------------------------
# Pergunta: os fiduciais da Mag (inteiros) e da Gama apontam para o mesmo
# lugar? Regras: pareamento por (Flight, Line, FIDUCIAL), nunca pela ordem;
# duplicatas de fiducial são tratadas à parte (a 1ª ocorrência é usada nas
# estatísticas do cenário A; o cenário B exclui os fiduciais duplicados).
# ======================================================================

@dataclass
class AcumAuditoria:
    gama_lidos: int = 0
    gama_invalidos: int = 0
    gama_dup: int = 0
    gama_unicos: int = 0
    mag_lidos: int = 0
    mag_invalidos: int = 0
    mag_nao_inteiros: int = 0
    mag_int: int = 0
    mag_dup: int = 0
    mag_unicos: int = 0
    casados: int = 0
    mag_sem_gama: int = 0
    gama_sem_mag: int = 0
    gama_sem_mag_por_linha: Counter = field(default_factory=Counter)
    gama_sem_mag_lista: list = field(default_factory=list)
    grupos_dup: int = 0
    grupos_dup_identicos: int = 0
    grupos_dup_conflitantes: int = 0
    grupos_dup_sem_gama: int = 0
    grupos_primeira_mais_proxima: int = 0
    dist_dup: list = field(default_factory=list)
    p_dx: list = field(default_factory=list)
    p_dy: list = field(default_factory=list)
    p_err: list = field(default_factory=list)
    p_amb: list = field(default_factory=list)
    top: list = field(default_factory=list)
    seq_gama: list = field(default_factory=list)
    seq_mag: list = field(default_factory=list)
    divergencias: list = field(default_factory=list)
    blocos: int = 0


def _adicionar_top(heap, item, limite):
    """Mantém só os maiores erros (heap de tamanho limitado)."""
    if len(heap) < limite:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def _processar_par_auditoria(bg, bm, ac, escritor_dup, contador):
    # Índice gama: primeira ocorrência de cada fiducial
    indice_gama = {}
    for fid, x, y, _n in bg.registros:
        ch = chave_fiducial(fid)
        if ch in indice_gama:
            ac.gama_dup += 1
        else:
            indice_gama[ch] = (x, y)
    ac.gama_unicos += len(indice_gama)

    # Índice mag: primeira ocorrência + extras (duplicatas)
    primeira = {}
    extras = defaultdict(list)
    for fid, x, y, n in bm.registros:
        ch = chave_fiducial(fid)
        if ch in primeira:
            extras[ch].append((x, y, n))
        else:
            primeira[ch] = (x, y, n)
    ac.mag_int += len(bm.registros)
    ac.mag_unicos += len(primeira)
    ac.mag_dup += sum(len(v) for v in extras.values())

    # Duplicatas: exporta todas as ocorrências de cada grupo
    for ch, outros in extras.items():
        ocorr = [primeira[ch]] + outros
        xp, yp, _ = ocorr[0]
        g = indice_gama.get(ch)
        d_prim = [math.hypot(x - xp, y - yp) for x, y, _ in ocorr]
        d_gama = ([math.hypot(x - g[0], y - g[1]) for x, y, _ in ocorr]
                  if g is not None else [None] * len(ocorr))

        ac.grupos_dup += 1
        ac.dist_dup.extend(d_prim[1:])
        if max(d_prim) <= TOL_COORD_DUPLICATA:
            ac.grupos_dup_identicos += 1
        else:
            ac.grupos_dup_conflitantes += 1
        if g is None:
            ac.grupos_dup_sem_gama += 1
        elif d_gama[0] <= min(d_gama) + 1e-12:
            ac.grupos_primeira_mais_proxima += 1

        for i, (x, y, n) in enumerate(ocorr):
            escritor_dup.writerow([
                bm.voo, bm.linha, f"{ch:.4f}", len(ocorr), i + 1, n,
                f"{x:.3f}", f"{y:.3f}", f"{d_prim[i]:.6f}",
                "" if g is None else f"{g[0]:.3f}",
                "" if g is None else f"{g[1]:.3f}",
                "" if d_gama[i] is None else f"{d_gama[i]:.6f}",
            ])

    # Pareamento único (1ª ocorrência de cada fiducial mag)
    dx_l, dy_l, er_l, am_l = [], [], [], []
    for ch, (xm, ym, _n) in primeira.items():
        g = indice_gama.get(ch)
        if g is None:
            ac.mag_sem_gama += 1
            continue
        xg, yg = g
        ddx, ddy = xg - xm, yg - ym
        e = math.hypot(ddx, ddy)
        dx_l.append(ddx)
        dy_l.append(ddy)
        er_l.append(e)
        am_l.append(ch in extras)
        ac.casados += 1
        _adicionar_top(ac.top, (e, next(contador), bm.voo, bm.linha, ch, ddx,
                                ddy, xg, yg, xm, ym, ch in extras),
                       N_MAIORES_ERROS)
    if er_l:
        ac.p_dx.append(np.asarray(dx_l))
        ac.p_dy.append(np.asarray(dy_l))
        ac.p_err.append(np.asarray(er_l))
        ac.p_amb.append(np.asarray(am_l, dtype=bool))

    # Fiduciais gama sem correspondência
    for ch, (xg, yg) in indice_gama.items():
        if ch not in primeira:
            ac.gama_sem_mag += 1
            ac.gama_sem_mag_por_linha[(bg.voo, bg.linha)] += 1
            ac.gama_sem_mag_lista.append((bg.voo, bg.linha, ch, xg, yg))


def _estatisticas_posicao(rel, titulo_txt, dx, dy, err):
    rel(f"\n{titulo_txt}")
    if len(err) == 0:
        rel("  Nenhuma correspondência.")
        return
    rel(f"  Pontos comparados: {len(err):,}")
    for nome, v in (("X (gama - mag)", dx), ("Y (gama - mag)", dy)):
        rel(f"  Diferença em {nome}:")
        rel(f"    média={np.mean(v):.6f}  desvio={np.std(v):.6f}  "
            f"média abs={np.mean(np.abs(v)):.6f}  máx abs={np.max(np.abs(v)):.6f}")
    rel("  Erro horizontal:")
    rel(f"    média={np.mean(err):.6f}  desvio={np.std(err):.6f}  "
        f"RMSE={np.sqrt(np.mean(err ** 2)):.6f}  máx={np.max(err):.6f}")
    pcts = (50, 90, 95, 99, 99.9, 100)
    vals = np.percentile(err, pcts)
    rel("    percentis: " + "  ".join(f"P{p}={v:.6f}" for p, v in zip(pcts, vals)))
    for lim in LIMIARES_ERRO:
        n = int(np.count_nonzero(err > lim))
        rel(f"    erro > {lim:g}: {n:,} ({100 * n / len(err):.4f}%)")


def _conferir(rel, nome, obtido):
    ref = REFERENCIA[nome]
    rel(f"  {nome}: obtido={obtido:,} | referência={ref:,} -> "
        f"{'OK' if obtido == ref else 'DIVERGE'}")


def etapa_auditoria():
    checar_entradas(ARQ_GAMA, ARQ_MAG)
    ac = AcumAuditoria()
    contador = itertools.count()
    t0 = time.time()

    caminho_dup = PASTA_RESULTADOS / "duplicatas_magnetometria.csv"
    with caminho_dup.open("w", newline="", encoding="utf-8") as f_dup:
        w_dup = csv.writer(f_dup, delimiter=";")
        w_dup.writerow(["flight", "line", "fiducial", "n_ocorrencias",
                        "ocorrencia", "linha_arquivo_mag", "x_mag", "y_mag",
                        "dist_ate_primeira", "x_gama", "y_gama", "dist_ate_gama"])

        pares = zip_longest(iterar_blocos(ARQ_GAMA, apenas_inteiros=False),
                            iterar_blocos(ARQ_MAG, apenas_inteiros=True),
                            fillvalue=None)
        for bg, bm in pares:
            ac.blocos += 1
            if bg is None or bm is None:
                ac.divergencias.append(
                    f"Quantidade diferente de blocos (bloco {ac.blocos}); interrompido.")
                break
            ac.seq_gama.append((bg.voo, bg.linha))
            ac.seq_mag.append((bm.voo, bm.linha))
            ac.gama_lidos += bg.n_lidos
            ac.gama_invalidos += bg.n_invalidos
            ac.mag_lidos += bm.n_lidos
            ac.mag_invalidos += bm.n_invalidos
            ac.mag_nao_inteiros += bm.n_nao_inteiros

            if (bg.voo, bg.linha) != (bm.voo, bm.linha):
                ac.divergencias.append(
                    f"Bloco {ac.blocos}: Gama=({bg.voo},{bg.linha}) "
                    f"Mag=({bm.voo},{bm.linha})")
                continue
            _processar_par_auditoria(bg, bm, ac, w_dup, contador)

            if ac.blocos % 100 == 0:
                print(f"  blocos: {ac.blocos} | pareados: {ac.casados:,} | "
                      f"{time.time() - t0:.0f}s")

    # --- consolidação ---
    if ac.p_err:
        dx, dy = np.concatenate(ac.p_dx), np.concatenate(ac.p_dy)
        err, amb = np.concatenate(ac.p_err), np.concatenate(ac.p_amb)
    else:
        dx = dy = err = np.array([])
        amb = np.array([], dtype=bool)

    voos_g = {v for v, _ in ac.seq_gama}
    voos_m = {v for v, _ in ac.seq_mag}
    lin_g = {l for _, l in ac.seq_gama}
    lin_m = {l for _, l in ac.seq_mag}

    R = []
    rel = R.append
    rel("=" * 72)
    rel("AUDITORIA DE INTEGRAÇÃO - MAGNETOMETRIA x GAMAESPECTROMETRIA")
    rel("=" * 72)
    rel("\n1. ARQUIVOS")
    rel(f"Gama: {ARQ_GAMA.name}\nMag:  {ARQ_MAG.name}")

    rel("\n2. ORGANIZAÇÃO")
    rel(f"Blocos (linhas de voo) processados: {ac.blocos}")
    rel(f"Voos distintos gama/mag: {len(voos_g)} / {len(voos_m)}")
    rel(f"Identificadores de linha gama/mag: {len(lin_g)} / {len(lin_m)}")
    rel(f"Sequência (Flight, Line) idêntica: "
        f"{'SIM' if ac.seq_gama == ac.seq_mag else 'NÃO'}")
    rel(f"Voos exclusivos gama: {sorted(voos_g - voos_m) or 'nenhum'}")
    rel(f"Voos exclusivos mag: {sorted(voos_m - voos_g) or 'nenhum'}")
    rel(f"Divergências de sequência: {len(ac.divergencias)}")
    for d in ac.divergencias[:50]:
        rel(f"  - {d}")

    rel("\n3. CONTAGENS")
    rel(f"Gama: registros válidos lidos: {ac.gama_lidos:,}")
    rel(f"Gama: linhas de dados inválidas: {ac.gama_invalidos:,}")
    rel(f"Gama: fiduciais únicos: {ac.gama_unicos:,} (duplicatas: {ac.gama_dup:,})")
    rel(f"Mag: registros válidos lidos (todas as taxas): {ac.mag_lidos:,}")
    rel(f"Mag: linhas de dados inválidas: {ac.mag_invalidos:,}")
    rel(f"Mag: registros com fiducial não inteiro (descartados): {ac.mag_nao_inteiros:,}")
    rel(f"Mag: registros com fiducial inteiro: {ac.mag_int:,}")
    rel(f"Mag: fiduciais inteiros únicos: {ac.mag_unicos:,}")
    rel(f"Mag: duplicatas de fiducial inteiro: {ac.mag_dup:,}")
    rel(f"Correspondências únicas (gama x mag): {ac.casados:,}")
    rel(f"Fiduciais mag únicos sem correspondência na gama: {ac.mag_sem_gama:,}")
    rel(f"Fiduciais gama sem correspondência na mag: {ac.gama_sem_mag:,}")
    rel("\n   Conferência com a análise anterior:")
    _conferir(rel, "Registros gama", ac.gama_unicos + ac.gama_dup)
    _conferir(rel, "Registros magnéticos com fiducial inteiro", ac.mag_int)
    _conferir(rel, "Duplicatas magnéticas", ac.mag_dup)
    _conferir(rel, "Fiduciais magnéticos únicos", ac.mag_unicos)
    _conferir(rel, "Fiduciais gama sem correspondência", ac.gama_sem_mag)

    rel("\n4. DUPLICATAS MAGNÉTICAS")
    rel(f"Grupos de fiduciais duplicados: {ac.grupos_dup:,}")
    rel(f"  com coordenadas idênticas (<= {TOL_COORD_DUPLICATA} un.): "
        f"{ac.grupos_dup_identicos:,}")
    rel(f"  com coordenadas conflitantes: {ac.grupos_dup_conflitantes:,}")
    rel(f"  sem fiducial gama correspondente: {ac.grupos_dup_sem_gama:,}")
    rel(f"  grupos em que a 1ª ocorrência é a mais próxima da gama: "
        f"{ac.grupos_primeira_mais_proxima:,}")
    if ac.dist_dup:
        d = np.asarray(ac.dist_dup)
        rel(f"Distância entre ocorrência extra e a primeira: média={d.mean():.6f}  "
            f"mediana={np.median(d):.6f}  máx={d.max():.6f}")
    rel("Detalhes: duplicatas_magnetometria.csv")

    rel("\n5. POSICIONAMENTO (unidades de X/Y do arquivo)")
    _estatisticas_posicao(rel, "Cenário A - todas as correspondências únicas "
                               "(1ª ocorrência mag):", dx, dy, err)
    sel = ~amb
    _estatisticas_posicao(rel, "Cenário B - únicas, excluindo fiduciais com "
                               "duplicata mag:", dx[sel], dy[sel], err[sel])

    rel("\n6. FIDUCIAIS GAMA SEM CORRESPONDÊNCIA")
    rel(f"Total: {ac.gama_sem_mag:,} (lista completa em gama_sem_correspondencia.csv)")
    rel("Linhas com mais casos (Flight, Line, n):")
    for (v, l), n in ac.gama_sem_mag_por_linha.most_common(10):
        rel(f"  {v}, {l}: {n}")

    rel("\n7. OBSERVAÇÕES")
    rel("Pareamento por (Flight, Line, FIDUCIAL); nunca pela ordem dos registros.")
    rel("Coordenadas originais inalteradas; nenhuma interpolação realizada.")

    # CSVs de apoio
    with (PASTA_RESULTADOS / "maiores_erros.csv").open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["erro_horizontal", "flight", "line", "fiducial", "delta_x",
                    "delta_y", "x_gama", "y_gama", "x_mag", "y_mag",
                    "fiducial_duplicado_na_mag"])
        for (e, _c, v, l, ch, ddx, ddy, xg, yg, xm, ym, amb_f) in sorted(
                ac.top, reverse=True):
            w.writerow([f"{e:.6f}", v, l, f"{ch:.4f}", f"{ddx:.6f}", f"{ddy:.6f}",
                        f"{xg:.3f}", f"{yg:.3f}", f"{xm:.3f}", f"{ym:.3f}",
                        int(amb_f)])
    with (PASTA_RESULTADOS / "gama_sem_correspondencia.csv").open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["flight", "line", "fiducial", "x_gama", "y_gama"])
        for v, l, ch, xg, yg in ac.gama_sem_mag_lista:
            w.writerow([v, l, f"{ch:.4f}", f"{xg:.3f}", f"{yg:.3f}"])

    salvar_relatorio("relatorio_integracao.txt", R)


# ======================================================================
# ETAPA 2 - RECONHECIMENTO ESPACIAL
# ----------------------------------------------------------------------
# Extensão da área, espaçamento ao longo e entre linhas, direção do voo e
# um mapa das linhas. Serve para escolher a célula da grade.
# ======================================================================

def _varrer_linhas_espacial(caminho):
    """Lê o arquivo linha de voo por linha de voo, guardando só resumos."""
    linhas, passos = [], []
    mapa_x, mapa_y = [], []
    xs, ys = [], []
    n_dados = 0

    def fechar():
        if len(xs) < 2:
            return
        x, y = np.array(xs), np.array(ys)
        passos.append(np.hypot(np.diff(x), np.diff(y)))
        linhas.append(dict(x0=x[0], y0=y[0], x1=x[-1], y1=y[-1],
                           cx=x.mean(), cy=y.mean(),
                           xmin=x.min(), xmax=x.max(), ymin=y.min(), ymax=y.max()))

    for tipo, valor, _n in ler_xyz(caminho):
        if tipo == "dado":
            c = valor.split(None, 3)
            try:
                x, y = float(c[0]), float(c[1])
            except (ValueError, IndexError):
                continue
            xs.append(x)
            ys.append(y)
            n_dados += 1
            if n_dados % PASSO_MAPA == 0:
                mapa_x.append(x)
                mapa_y.append(y)
        else:
            fechar()
            xs.clear()
            ys.clear()
    fechar()
    return (linhas, np.concatenate(passos), np.array(mapa_x), np.array(mapa_y),
            n_dados)


def etapa_espacial():
    checar_entradas(ARQ_GAMA, ARQ_MAG)
    R = []
    rel = R.append
    rel("RECONHECIMENTO ESPACIAL (somente leitura)")
    for arq in (ARQ_GAMA, ARQ_MAG):
        rel(f"\n=== Cabeçalho de {arq.name} (até 80 linhas) ===")
        for t in cabecalho(arq):
            rel(t)

    print("Lendo a gamaespectrometria...")
    linhas, passos, mx, my, n = _varrer_linhas_espacial(ARQ_GAMA)
    xmin = min(l["xmin"] for l in linhas)
    xmax = max(l["xmax"] for l in linhas)
    ymin = min(l["ymin"] for l in linhas)
    ymax = max(l["ymax"] for l in linhas)

    rel("\n=== EXTENSÃO DA ÁREA (gama) ===")
    rel(f"Pontos de dados: {n:,} | linhas de voo: {len(linhas)}")
    rel(f"X: {xmin:.2f} a {xmax:.2f}  (largura {xmax - xmin:,.0f})")
    rel(f"Y: {ymin:.2f} a {ymax:.2f}  (altura  {ymax - ymin:,.0f})")
    if abs(xmax) <= 180 and abs(ymax) <= 90:
        rel("Indício: parecem coordenadas GEOGRÁFICAS (graus).")
    else:
        rel("Indício: parecem coordenadas PROJETADAS (provavelmente metros).")

    rel("\n=== ESPAÇAMENTO AO LONGO DA LINHA ===")
    p5, p50, p95 = np.percentile(passos, [5, 50, 95])
    rel(f"P5={p5:.2f}  mediana={p50:.2f}  P95={p95:.2f}")

    ang = np.array([math.atan2(l["y1"] - l["y0"], l["x1"] - l["x0"]) for l in linhas])
    theta = 0.5 * math.atan2(np.sin(2 * ang).mean(), np.cos(2 * ang).mean())
    graus = math.degrees(theta) % 180
    dif = np.abs(((ang - theta + math.pi / 2) % math.pi) - math.pi / 2)
    frac = float(np.mean(dif < math.radians(15)))
    azimute = round((90 - graus) % 180, 1) % 180
    rel("\n=== DIREÇÃO DAS LINHAS DE VOO ===")
    rel(f"Direção dominante: {graus:.1f} graus a partir do eixo X "
        f"(azimute aproximado {azimute:.1f} graus a partir do Norte)")
    rel(f"Linhas dentro de 15 graus dessa direção: {100 * frac:.1f}%")

    cx = np.array([l["cx"] for l in linhas])
    cy = np.array([l["cy"] for l in linhas])
    perp = np.sort(-math.sin(theta) * cx + math.cos(theta) * cy)
    d = np.diff(perp)
    d = d[(d > 20) & (d < 5000)]
    rel("\n=== ESPAÇAMENTO ENTRE LINHAS (aproximado) ===")
    if len(d):
        q10, q50, q90 = np.percentile(d, [10, 50, 90])
        rel(f"P10={q10:.1f}  mediana={q50:.1f}  P90={q90:.1f}")
        rel(f"Célula sugerida (~1/4 do espaçamento mediano): {q50 / 4:.1f}")
    else:
        rel("Não foi possível estimar (linhas não regulares?).")

    rel("\n=== CONFERÊNCIA COM A CONFIGURAÇÃO DA GRADE ===")
    rel(f"Extensão configurada: X {XMIN:.2f}-{XMAX:.2f} | Y {YMIN:.2f}-{YMAX:.2f}")
    dentro = (xmin >= XMIN - 1 and xmax <= XMAX + 1
              and ymin >= YMIN - 1 and ymax <= YMAX + 1)
    rel("Dados dentro da extensão configurada: " + ("SIM" if dentro else
        "NÃO -> ajuste XMIN/XMAX/YMIN/YMAX no topo do programa"))

    plt = obter_pyplot()
    if plt is not None:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.scatter(mx, my, s=0.3, color="k")
        ax.set_aspect("equal")
        ax.set_xlabel("X (unidades do arquivo)")
        ax.set_ylabel("Y (unidades do arquivo)")
        ax.set_title("Linhas de voo - gamaespectrometria (amostra)")
        fig.savefig(PASTA_RESULTADOS / "mapa_linhas_voo.png", dpi=150,
                    bbox_inches="tight")
        plt.close(fig)
    salvar_relatorio("reconhecimento_espacial.txt", R)


# ======================================================================
# ETAPA 3 - QUALIDADE DAS COLUNAS
# ----------------------------------------------------------------------
# Estatísticas por coluna (mínimo, máximo, percentis, negativos, dummies) e
# teste de que MAGIGRF = MAGMIC - IGRF, registro a registro. Não altera nem
# remove dados (valores negativos de UCOR, por exemplo, são só contados).
# ======================================================================

def _perfil_colunas(titulo_txt, arr, nomes, n_dados, n_nao_num, rel):
    rel(f"\n{titulo_txt}")
    rel(f"Registros de dados no arquivo: {n_dados:,} | amostrados: {len(arr):,} "
        f"| linhas com valor não numérico: {n_nao_num:,}")
    for j, nome in enumerate(nomes):
        v = arr[:, 2 + j]
        fin = np.isfinite(v)
        vf = v[fin]
        n_dummy = int(np.isin(v, DUMMIES).sum() + (np.abs(v) >= 1e30).sum())
        neg = int((vf < 0).sum())
        p = np.percentile(vf, [0.1, 1, 50, 99, 99.9])
        rel(f"{nome:8s} min={vf.min():.3f} máx={vf.max():.3f} "
            f"média={vf.mean():.3f} dp={vf.std():.3f} "
            f"negativos={neg:,} ({100 * neg / len(vf):.2f}%) "
            f"não-finitos={int((~fin).sum())} dummies={n_dummy}")
        rel(f"         P0.1={p[0]:.3f} P1={p[1]:.3f} P50={p[2]:.3f} "
            f"P99={p[3]:.3f} P99.9={p[4]:.3f}")


def etapa_qualidade():
    checar_entradas(ARQ_GAMA, ARQ_MAG)
    R = ["PERFIL DE QUALIDADE DAS COLUNAS (sem alteração de dados)"]
    rel = R.append

    print("Lendo gama...")
    g, nd, nn = ler_colunas(ARQ_GAMA, list(COLS_GAMA_QUALIDADE.values()),
                            PASSO_QUALIDADE_GAMA)
    _perfil_colunas("GAMAESPECTROMETRIA", g, list(COLS_GAMA_QUALIDADE), nd, nn, rel)

    print("Lendo magnetometria...")
    m, nd, nn = ler_colunas(ARQ_MAG, list(COLS_MAG_QUALIDADE.values()),
                            PASSO_QUALIDADE_MAG)
    _perfil_colunas("MAGNETOMETRIA", m, list(COLS_MAG_QUALIDADE), nd, nn, rel)

    d = {k: m[:, 2 + j] for j, k in enumerate(COLS_MAG_QUALIDADE)}
    rel("\nTESTE DE IDENTIDADE (registro a registro, amostra uniforme do arquivo)")
    testes = {
        "MAGIGRF - (MAGMIC - IGRF)": d["MAGIGRF"] - (d["MAGMIC"] - d["IGRF"]),
        "MAGIGRF - (MAGNIV - IGRF)": d["MAGIGRF"] - (d["MAGNIV"] - d["IGRF"]),
        "MAGIGRF - (MAGCOR - IGRF)": d["MAGIGRF"] - (d["MAGCOR"] - d["IGRF"]),
        "MAGMIC - MAGNIV": d["MAGMIC"] - d["MAGNIV"],
        "MAGNIV - MAGCOR": d["MAGNIV"] - d["MAGCOR"],
        "MAGCOR - MAGCOM": d["MAGCOR"] - d["MAGCOM"],
    }
    for nome, v in testes.items():
        rel(f"{nome:28s} média={v.mean():10.4f} dp={v.std():9.4f} "
            f"máx|.|={np.abs(v).max():10.4f}")
    rel("Se MAGIGRF = MAGMIC - IGRF, a 1ª linha tem dp e máx|.| ~ 0.")
    salvar_relatorio("qualidade_colunas.txt", R)


# ======================================================================
# ETAPA 4 - GRADE COMUM DE 125 m
# ----------------------------------------------------------------------
# 1) cada amostra vai para a célula onde cai e as células guardam a média;
# 2) as lacunas ENTRE as linhas de voo (N-S, a 500 m) são interpoladas linha
#    da grade por linha da grade (versão simples da gridagem bidirecional);
# 3) lacunas grandes (> MAX_VAZIO células) ficam em branco (NaN).
# ======================================================================

def _acumular_grade(caminho, colunas, so_inteiros):
    """Lê em streaming e acumula soma e contagem por célula."""
    n_cel = NX * NY
    somas = np.zeros((len(colunas), n_cel))
    cont = np.zeros(n_cel, dtype=np.int32)
    max_split = max(colunas)
    buf = []
    st = {"lidos": 0, "fora": 0, "dummies": 0, "invalidos": 0}

    def esvaziar():
        if not buf:
            return
        a = np.array(buf)
        buf.clear()
        ix = np.floor((a[:, 0] - X0) / DX).astype(np.int64)
        iy = np.floor((a[:, 1] - Y0) / DX).astype(np.int64)
        ok = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
        st["fora"] += int((~ok).sum())
        a, ix, iy = a[ok], ix[ok], iy[ok]
        flat = iy * NX + ix
        np.add.at(cont, flat, 1)
        for k in range(len(colunas)):
            np.add.at(somas[k], flat, a[:, 2 + k])

    for tipo, texto, _n in ler_xyz(caminho):
        if tipo != "dado":
            continue
        if so_inteiros:
            c3 = texto.split(None, 3)
            try:
                fid = float(c3[2])
            except (ValueError, IndexError):
                continue
            if abs(fid - round(fid)) > TOL_FIDUCIAL_INTEIRO:
                continue
        c = texto.split(None, max_split)
        try:
            reg = [float(c[0]), float(c[1])] + [float(c[i - 1]) for i in colunas]
        except (ValueError, IndexError):
            st["invalidos"] += 1
            continue
        if not all(math.isfinite(v) for v in reg):
            st["invalidos"] += 1
            continue
        if any(v in DUMMIES for v in reg[2:]):
            st["dummies"] += 1
            continue
        st["lidos"] += 1
        buf.append(reg)
        if len(buf) >= 200_000:
            esvaziar()
    esvaziar()
    return somas, cont, st


def _nos_da_linha(occ, vals):
    """
    Em cada fileira da grade, uma linha de voo ocupa 1 ou 2 células vizinhas.
    Fundimos essas células em um único 'nó' (posição e valor médios) para que a
    interpolação não trate a mesma linha de voo como dois pontos quase colados.
    """
    inicios = np.r_[0, np.flatnonzero(np.diff(occ) > 1) + 1]
    contagem = np.diff(np.r_[inicios, len(occ)])
    pos = np.add.reduceat(occ.astype(np.float64), inicios) / contagem
    val = np.add.reduceat(vals, inicios) / contagem
    return pos, val


def _interpolar_entre_linhas(medias, tem, metodo):
    """
    Interpola cada fileira da grade (eixo X) entre as linhas de voo (N-S).
    metodo = "linear" ou "akima" (spline suave; melhor para derivadas).
    Onde há medida direta, o valor medido é mantido.
    """
    Akima = None
    if metodo == "akima":
        Akima = importar("scipy.interpolate",
                         "conda install -c conda-forge scipy").Akima1DInterpolator
    out = np.full((NY, NX), np.nan, dtype=np.float32)
    cols = np.arange(NX)
    for j in range(NY):
        tem_j = tem[j]
        occ = np.flatnonzero(tem_j)
        if len(occ) == 0:
            continue
        pos, val = _nos_da_linha(occ, medias[j, occ])
        if len(pos) < 2:                      # só uma linha de voo nesta fileira
            out[j, occ] = medias[j, occ]
            continue
        if Akima is not None and len(pos) >= 4:
            linha = Akima(pos, val)(cols)
        else:
            linha = np.interp(cols, pos, val)
        idx = np.searchsorted(pos, cols)
        esq = pos[np.clip(idx - 1, 0, len(pos) - 1)]
        dire = pos[np.clip(idx, 0, len(pos) - 1)]
        invalido = (cols < pos[0]) | (cols > pos[-1]) | ((dire - esq) > MAX_VAZIO)
        linha[invalido] = np.nan
        linha[tem_j] = medias[j, tem_j]       # mantém a média medida
        out[j] = linha
    return out


def _construir_grades(caminho, variaveis, so_inteiros, rel, nome, metodo):
    print(f"Lendo {nome}...")
    somas, cont, st = _acumular_grade(caminho, list(variaveis.values()), so_inteiros)
    rel(f"\n{nome}: registros usados={st['lidos']:,} | fora da grade={st['fora']:,} "
        f"| dummies descartados={st['dummies']:,} | inválidos={st['invalidos']:,}")
    tem = (cont > 0).reshape(NY, NX)
    rel(f"  células com medida direta: {int(tem.sum()):,} de {NX * NY:,} "
        f"({100 * tem.mean():.1f}%)")
    grades = {}
    for k, nome_var in enumerate(variaveis):
        medias = (somas[k] / np.maximum(cont, 1)).reshape(NY, NX)
        grades[nome_var] = _interpolar_entre_linhas(medias, tem, metodo)
    return grades, cont.reshape(NY, NX).astype(np.uint16)


def etapa_grade():
    checar_entradas(ARQ_GAMA, ARQ_MAG)
    R = [f"GRADE {DX:g} m | {CRS_PROJETO} | NX={NX} NY={NY} | X0={X0} Y0={Y0}"]
    rel = R.append

    rel(f"Interpolação entre linhas: gama={METODO_INTERP['gama']} | "
        f"mag={METODO_INTERP['mag']}")
    g_gama, n_gama = _construir_grades(ARQ_GAMA, VARS_GAMA, False, rel,
                                       "Gamaespectrometria", METODO_INTERP["gama"])
    g_mag, n_mag = _construir_grades(ARQ_MAG, VARS_MAG, True, rel,
                                     "Magnetometria (fiducial inteiro)",
                                     METODO_INTERP["mag"])
    grades = {**g_gama, **g_mag}

    rel("\nESTATÍSTICAS DAS GRADES (células válidas)")
    for nome, g in grades.items():
        v = g[np.isfinite(g)]
        p = np.percentile(v, [1, 50, 99])
        rel(f"{nome:8s} [{UNIDADES[nome]}] válidas={v.size:,} min={v.min():.3f} "
            f"P1={p[0]:.3f} P50={p[1]:.3f} P99={p[2]:.3f} máx={v.max():.3f} "
            f"negativos={int((v < 0).sum()):,}")

    np.savez_compressed(PASTA_GRADE / "grade_125m.npz",
                        x_centros=X0 + (np.arange(NX) + 0.5) * DX,
                        y_centros=Y0 + (np.arange(NY) + 0.5) * DX,
                        n_gama=n_gama, n_mag=n_mag,
                        crs=CRS_PROJETO, celula=DX, **grades)

    plt = obter_pyplot()
    if plt is not None:
        ext = (X0, X1, Y0, Y1)
        for nome, g in grades.items():
            v = g[np.isfinite(g)]
            lo, hi = np.percentile(v, [2, 98])
            fig, ax = plt.subplots(figsize=(6, 11))
            im = ax.imshow(g, origin="lower", extent=ext, vmin=lo, vmax=hi,
                           cmap="viridis")
            fig.colorbar(im, ax=ax, shrink=0.6, label=f"{nome} ({UNIDADES[nome]})")
            ax.set_title(f"{nome} - grade {DX:g} m")
            ax.set_xlabel("X (m, UTM 22S)")
            ax.set_ylabel("Y (m, UTM 22S)")
            fig.savefig(PASTA_RESULTADOS / f"mapa_{nome}.png", dpi=130,
                        bbox_inches="tight")
            plt.close(fig)
    salvar_relatorio("grade_125m_relatorio.txt", R)


# ======================================================================
# ETAPA 5 - ATRIBUTOS MAGNÉTICOS DERIVADOS (ASA e inclinação)
# ----------------------------------------------------------------------
# A partir da grade de MAGIGRF calcula, por FFT:
#   ASA  = amplitude do sinal analítico = sqrt(dx2 + dy2 + dz2)   [nT/m]
#   TILT = atan(dz / sqrt(dx2 + dy2)) do campo magnético         [graus]
#   ISA  = mesma inclinação aplicada ao ASA (inclinação do sinal analítico)
# O ASA e a ISA dependem pouco da direção de magnetização, o que importa aqui:
# a latitude magnética de Carajás é muito baixa. A derivada vertical usa
# z positivo para baixo (Miller e Singh, 1994): positiva sobre anomalias positivas.
# ======================================================================

def _preencher_lacunas(campo):
    """Preenche NaN com o valor válido mais próximo (só para permitir a FFT)."""
    ndimage = importar("scipy.ndimage", "conda install -c conda-forge scipy")
    invalido = ~np.isfinite(campo)
    if not invalido.any():
        return campo.astype(np.float64)
    idx = ndimage.distance_transform_edt(invalido, return_distances=False,
                                         return_indices=True)
    return campo[tuple(idx)].astype(np.float64)


def _derivadas_fft(campo, sigma_m):
    """dF/dx, dF/dy e dF/dz (z para baixo) por FFT, com filtro gaussiano."""
    pad = PAD_CELULAS
    f = np.pad(campo, pad, mode="reflect")
    ny, nx = f.shape
    kx = (2 * np.pi * np.fft.fftfreq(nx, d=DX))[None, :]
    ky = (2 * np.pi * np.fft.fftfreq(ny, d=DX))[:, None]
    k = np.sqrt(kx ** 2 + ky ** 2)
    F = np.fft.fft2(f) * np.exp(-0.5 * (sigma_m * k) ** 2)
    miolo = (slice(pad, -pad), slice(pad, -pad))
    dfdx = np.fft.ifft2(1j * kx * F).real[miolo]
    dfdy = np.fft.ifft2(1j * ky * F).real[miolo]
    dfdz = np.fft.ifft2(k * F).real[miolo]
    return dfdx, dfdy, dfdz


def _mapa_png(arquivo, grade, rotulo, cmap="viridis", vmin=None, vmax=None):
    plt = obter_pyplot()
    if plt is None:
        return
    if vmin is None or vmax is None:
        vmin, vmax = np.percentile(grade[np.isfinite(grade)], [2, 98])
    fig, ax = plt.subplots(figsize=(6, 11))
    im = ax.imshow(grade, origin="lower", extent=(X0, X1, Y0, Y1),
                   vmin=vmin, vmax=vmax, cmap=cmap)
    fig.colorbar(im, ax=ax, shrink=0.6, label=rotulo)
    ax.set_title(f"{rotulo} - grade {DX:g} m")
    ax.set_xlabel("X (m, UTM 22S)")
    ax.set_ylabel("Y (m, UTM 22S)")
    fig.savefig(PASTA_RESULTADOS / arquivo, dpi=130, bbox_inches="tight")
    plt.close(fig)


def etapa_atributos():
    arq = PASTA_GRADE / "grade_125m.npz"
    if not arq.is_file():
        sys.exit(f"ERRO: {arq} não existe. Rode antes: "
                 "python pipeline_carajas.py grade")
    ndimage = importar("scipy.ndimage", "conda install -c conda-forge scipy")
    dados = np.load(arq)
    mag = dados["MAGIGRF"].astype(np.float64)

    invalido = ndimage.binary_dilation(~np.isfinite(mag),
                                       iterations=DILATACAO_MASCARA)
    campo = _preencher_lacunas(mag)

    dx, dy, dz = _derivadas_fft(campo, SUAVIZACAO_M)
    asa = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
    tilt = np.degrees(np.arctan2(dz, np.hypot(dx, dy)))

    ax_, ay_, az_ = _derivadas_fft(asa, SUAVIZACAO_ISA_M)
    isa = np.degrees(np.arctan2(az_, np.hypot(ax_, ay_)))

    derivados = {"ASA": asa, "TILT": tilt, "ISA": isa}
    for nome in derivados:
        g = derivados[nome].astype(np.float32)
        g[invalido] = np.nan
        derivados[nome] = g

    medido = (dados["n_gama"] > 0) & (dados["n_mag"] > 0)
    atributos = {nome: dados[nome] for nome in ("Kperc", "eU", "eTh", "CTCOR",
                                                "MAGIGRF")}
    atributos.update(derivados)
    np.savez_compressed(PASTA_GRADE / "atributos_125m.npz", medido=medido,
                        x_centros=dados["x_centros"], y_centros=dados["y_centros"],
                        crs=CRS_PROJETO, celula=DX, **atributos)

    R = [f"ATRIBUTOS MAGNÉTICOS DERIVADOS | grade {DX:g} m | suavização "
         f"{SUAVIZACAO_M:g} m (ASA/TILT) e {SUAVIZACAO_ISA_M:g} m (ISA)",
         f"Células mascaradas (lacunas + {DILATACAO_MASCARA} células ao redor): "
         f"{int(invalido.sum()):,}",
         f"Células com medida direta de gama e mag: {int(medido.sum()):,} "
         f"({100 * medido.mean():.1f}%)", ""]
    for nome, g in derivados.items():
        v = g[np.isfinite(g)]
        p = np.percentile(v, [1, 50, 99])
        unidade = "nT/m" if nome == "ASA" else "graus"
        R.append(f"{nome:5s} [{unidade}] válidas={v.size:,} min={v.min():.4f} "
                 f"P1={p[0]:.4f} P50={p[1]:.4f} P99={p[2]:.4f} máx={v.max():.4f}")
    R += ["", "Atenção: o enunciado diz 'inclinação do sinal analítico'. Foram "
              "gerados o TILT do campo (Miller e Singh) e a ISA (tilt do ASA); "
              "a escolha entre eles fica para a etapa de modelagem."]

    asa_log = np.log10(np.where(derivados["ASA"] > 0, derivados["ASA"], np.nan))
    _mapa_png("mapa_ASA.png", asa_log, "log10 ASA (nT/m)")
    _mapa_png("mapa_TILT.png", derivados["TILT"], "TILT (graus)", cmap="gray",
              vmin=-60, vmax=60)
    _mapa_png("mapa_ISA.png", derivados["ISA"], "ISA (graus)", cmap="gray",
              vmin=-60, vmax=60)
    salvar_relatorio("atributos_relatorio.txt", R)


# ======================================================================
# ETAPA 6 - RESUMO DA GEOLOGIA
# ----------------------------------------------------------------------
# Área (km2 e %) de cada unidade do mapa geológico dentro da grade.
# Usa o arquivo baixado por baixar_geologia.py.
# ======================================================================

def _carregar_geologia():
    """Lê o GeoJSON, reprojeta para o CRS do projeto e corrige geometrias."""
    gpd = importar("geopandas", "conda install -c conda-forge geopandas")
    if not ARQ_GEOLOGIA.is_file():
        sys.exit(f"ERRO: {ARQ_GEOLOGIA} não existe. Rode antes: "
                 "python baixar_geologia.py")
    gdf = gpd.read_file(ARQ_GEOLOGIA)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    gdf = gdf.to_crs(CRS_PROJETO)
    gdf["geometry"] = gdf.geometry.buffer(0)
    return gdf


def etapa_geologia():
    gdf = _carregar_geologia()          # importa geopandas (com aviso se faltar)
    from shapely.geometry import box    # shapely vem junto com o geopandas

    area_grade = box(X0, Y0, X1, Y1)
    gdf = gdf[gdf.intersects(area_grade)].copy()
    gdf["geometry"] = gdf.geometry.intersection(area_grade)
    gdf = gdf[~gdf.geometry.is_empty].copy()
    gdf["area_km2"] = gdf.geometry.area / 1e6

    total_caixa = area_grade.area / 1e6
    total_mapa = gdf["area_km2"].sum()

    resumo = (gdf.groupby("SIGLA")
              .agg(n_poligonos=("SIGLA", "size"), area_km2=("area_km2", "sum"),
                   NOME=("NOME", "first"), GRUPO=("GRUPO", "first"),
                   LITOTIPOS=("LITOTIPOS", "first"),
                   IDADE_MIN=("IDADE_MIN", "first"),
                   IDADE_MAX=("IDADE_MAX", "first"))
              .sort_values("area_km2", ascending=False))
    resumo["pct_area"] = 100 * resumo["area_km2"] / total_mapa
    resumo["pct_acumulado"] = resumo["pct_area"].cumsum()
    resumo.to_csv(PASTA_RESULTADOS / "resumo_unidades.csv", sep=";",
                  encoding="utf-8")

    mostrar = resumo.head(40).copy()
    mostrar["LITOTIPOS"] = mostrar["LITOTIPOS"].astype(str).str.slice(0, 60)
    mostrar["NOME"] = mostrar["NOME"].astype(str).str.slice(0, 45)
    R = ["RESUMO DAS UNIDADES GEOLÓGICAS (Pará 1:1.000.000, SGB 2008)",
         f"Área da grade: {total_caixa:,.0f} km2 | área coberta pelo mapa: "
         f"{total_mapa:,.0f} km2 ({100 * total_mapa / total_caixa:.1f}%)",
         f"Unidades distintas (SIGLA): {len(resumo)}",
         f"Unidades com >= 1% da área: {int((resumo['pct_area'] >= 1).sum())}",
         f"Unidades com >= 5% da área: {int((resumo['pct_area'] >= 5).sum())}",
         "", mostrar.to_string(float_format=lambda v: f"{v:,.1f}")]

    plt = obter_pyplot()
    if plt is not None:
        from matplotlib.patches import Patch
        top = list(resumo.index[:15])
        cmap = plt.get_cmap("tab20")
        fig, ax = plt.subplots(figsize=(7, 12))
        gdf[~gdf["SIGLA"].isin(top)].plot(ax=ax, color="lightgray", linewidth=0)
        handles = []
        for k, sigla in enumerate(top):
            gdf[gdf["SIGLA"] == sigla].plot(ax=ax, color=cmap(k), linewidth=0)
            handles.append(Patch(color=cmap(k), label=sigla))
        handles.append(Patch(color="lightgray", label="outras"))
        ax.legend(handles=handles, loc="center left",
                  bbox_to_anchor=(1, 0.5), fontsize=8)
        ax.set_xlim(X0, X1)
        ax.set_ylim(Y0, Y1)
        ax.set_title("Geologia (SGB, 1:1.000.000) - 15 maiores unidades")
        ax.set_xlabel("X (m, UTM 22S)")
        ax.set_ylabel("Y (m, UTM 22S)")
        fig.savefig(PASTA_RESULTADOS / "mapa_geologia.png", dpi=130,
                    bbox_inches="tight")
        plt.close(fig)
    salvar_relatorio("resumo_unidades.txt", R)


# ======================================================================
# ETAPA 7 - RÓTULOS NA GRADE
# ----------------------------------------------------------------------
# Converte as unidades (SIGLA) nas classes do dicionário CLASSES e as
# rasteriza na mesma grade da etapa 4. Células sem classe valem -1.
# ======================================================================

def etapa_rotulos():
    importar("rasterio", "conda install -c conda-forge rasterio")
    from rasterio.features import rasterize
    from rasterio.transform import from_origin

    gdf = _carregar_geologia()
    nomes = list(CLASSES)
    sigla_cod = {s: k for k, nome in enumerate(nomes) for s in CLASSES[nome]}
    ausentes = sorted(set(sigla_cod) - set(gdf["SIGLA"]))

    gdf["codigo"] = gdf["SIGLA"].map(sigla_cod)
    mapeadas = gdf.dropna(subset=["codigo"])
    formas = [(g, int(c)) for g, c in zip(mapeadas.geometry, mapeadas["codigo"])
              if not g.is_empty]

    transform = from_origin(X0, Y1, DX, DX)       # linha 0 = norte
    r = rasterize(formas, out_shape=(NY, NX), transform=transform,
                  fill=-1, dtype="int16", all_touched=False)
    rotulos = np.flipud(r).astype(np.int8)        # linha 0 = sul (como a grade)

    n_total, n_rot = rotulos.size, int((rotulos >= 0).sum())
    R = [f"ROTULOS NA GRADE {DX:g} m | {NX} x {NY} células",
         f"Células rotuladas: {n_rot:,} ({100 * n_rot / n_total:.1f}%) | "
         f"sem rótulo: {n_total - n_rot:,}", "",
         f"{'cod':>3}  {'classe':20s} {'células':>10} {'km2':>10} {'% rotuladas':>12}"]
    for k, nome in enumerate(nomes):
        n = int((rotulos == k).sum())
        R.append(f"{k:>3}  {nome:20s} {n:>10,} {n * DX * DX / 1e6:>10,.0f} "
                 f"{100 * n / max(n_rot, 1):>12.2f}")
    if ausentes:
        R += ["", f"ATENÇÃO: siglas do dicionário ausentes no mapa: {ausentes}"]

    campos = [c for c in ("SIGLA", "NOME", "NOME_PAI", "AMBIENTE_TECTONICO")
              if c in mapeadas.columns]
    aud = (mapeadas[campos].drop_duplicates("SIGLA")
           .assign(codigo=lambda d: d["SIGLA"].map(sigla_cod))
           .sort_values(["codigo", "SIGLA"]))
    R += ["", "AUDITORIA DOS AGRUPAMENTOS (hierarquia oficial do SGB)",
          aud.to_string(index=False, max_colwidth=40)]

    np.savez_compressed(PASTA_GRADE / "rotulos_125m.npz", rotulos=rotulos,
                        nomes=np.array(nomes), celula=DX, x0=X0, y0=Y0,
                        crs=CRS_PROJETO)

    plt = obter_pyplot()
    if plt is not None:
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        cores = plt.get_cmap("tab10")(np.arange(len(nomes)))
        fig, ax = plt.subplots(figsize=(7, 12))
        ax.imshow(np.ma.masked_less(rotulos, 0), origin="lower",
                  cmap=ListedColormap(cores), vmin=-0.5, vmax=len(nomes) - 0.5,
                  interpolation="nearest", extent=(X0, X1, Y0, Y1))
        ax.legend(handles=[Patch(color=cores[k], label=f"{k} {n}")
                           for k, n in enumerate(nomes)],
                  loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
        ax.set_title("Classes litológicas (v1) - grade 125 m")
        ax.set_xlabel("X (m, UTM 22S)")
        ax.set_ylabel("Y (m, UTM 22S)")
        fig.savefig(PASTA_RESULTADOS / "mapa_rotulos.png", dpi=130,
                    bbox_inches="tight")
        plt.close(fig)
    salvar_relatorio("rotulos_resumo.txt", R)


# ======================================================================
# ETAPA 8 - ANÁLISE EXPLORATÓRIA
# ----------------------------------------------------------------------
# Usa só células com medida direta de gama e mag e com rótulo (evita contar
# como independentes pixels que são interpolação uns dos outros).
# ======================================================================

def _carregar_amostras():
    """Devolve (idx, X, y, nomes): células válidas, atributos, classe e nomes."""
    arq_a = PASTA_GRADE / "atributos_125m.npz"
    arq_r = PASTA_GRADE / "rotulos_125m.npz"
    for arq, etapa in ((arq_a, "atributos"), (arq_r, "rotulos")):
        if not arq.is_file():
            sys.exit(f"ERRO: {arq} não existe. Rode antes: "
                     f"python pipeline_carajas.py {etapa}")
    at = np.load(arq_a)
    rot = np.load(arq_r)
    rotulos = rot["rotulos"].ravel()
    if at["medido"].size != rotulos.size:
        sys.exit("ERRO: atributos e rótulos têm tamanhos diferentes "
                 "(grades diferentes). Rode 'grade atributos rotulos' de novo.")
    nomes = [str(n) for n in rot["nomes"]]
    valido = at["medido"].ravel() & (rotulos >= 0)
    colunas = []
    for nome in FEATURES:
        v = at[nome].ravel()
        valido &= np.isfinite(v)
        colunas.append(v)
    idx = np.flatnonzero(valido)
    X = np.column_stack([c[idx] for c in colunas]).astype(np.float32)
    y = rotulos[idx].astype(np.int64)
    return idx, X, y, nomes


def _transformar(X):
    """Cópia dos atributos com log10(ASA) (cauda pesada); resto inalterado."""
    Xt = X.astype(np.float64).copy()
    if "ASA" in FEATURES:
        j = FEATURES.index("ASA")
        Xt[:, j] = np.log10(np.maximum(Xt[:, j], 1e-6))
    return Xt


def _subamostrar(indices, n_max, rng):
    if len(indices) <= n_max:
        return indices
    return rng.choice(indices, size=n_max, replace=False)


def _nomes_features():
    return ["log10(ASA)" if f == "ASA" else f for f in FEATURES]


def etapa_exploratoria():
    importar("sklearn", "conda install -c conda-forge scikit-learn")
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    from sklearn.preprocessing import StandardScaler

    idx, X, y, nomes = _carregar_amostras()
    ncl = len(nomes)
    rng = np.random.default_rng(SEMENTE)
    sub = _subamostrar(np.arange(len(y)), N_EXPLORATORIA, rng)
    Xt = _transformar(X)
    Xs, ys = Xt[sub], y[sub]
    nf = _nomes_features()

    R = ["ANÁLISE EXPLORATÓRIA",
         f"Células usadas (medida direta + rótulo + atributos válidos): {len(y):,}",
         f"Amostra para PCA/K-means: {len(sub):,}", "",
         "1. ESTATÍSTICA DESCRITIVA (todas as células usadas; ASA em log10)"]
    for j, nome in enumerate(nf):
        v = Xt[:, j]
        p = np.percentile(v, [1, 50, 99])
        R.append(f"{nome:11s} min={v.min():10.3f} P1={p[0]:9.3f} P50={p[1]:9.3f} "
                 f"P99={p[2]:9.3f} máx={v.max():10.3f} média={v.mean():9.3f} "
                 f"dp={v.std():9.3f}")

    R += ["", "2. MEDIANA POR CLASSE (colunas = atributos)",
          f"{'classe':20s} {'células':>9s} " + " ".join(f"{n:>11s}" for n in nf)]
    linhas_csv = []
    for c in range(ncl):
        sel = Xt[y == c]
        med = np.median(sel, axis=0)
        q25, q75 = np.percentile(sel, [25, 75], axis=0)
        R.append(f"{nomes[c]:20s} {len(sel):>9,d} " + " ".join(f"{m:11.3f}" for m in med))
        linhas_csv.append([nomes[c], len(sel)] + [f"{v:.4f}" for trio in
                          zip(med, q25, q75) for v in trio])
    with (PASTA_RESULTADOS / "exploratoria_estatisticas_por_classe.csv").open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["classe", "celulas"] + [f"{n}_{k}" for n in nf
                                            for k in ("mediana", "p25", "p75")])
        w.writerows(linhas_csv)

    corr = np.corrcoef(Xs.T)
    R += ["", "3. CORRELAÇÃO DE PEARSON (amostra)",
          " " * 12 + " ".join(f"{n:>11s}" for n in nf)]
    for i, n in enumerate(nf):
        R.append(f"{n:11s} " + " ".join(f"{corr[i, k]:11.2f}" for k in range(len(nf))))

    # Extremos (ex.: anomalias magnéticas de milhares de nT) dominariam a PCA;
    # por isso recortamos nos percentis WINSORIZAR_PCT antes de padronizar.
    lo, hi = np.percentile(Xs, WINSORIZAR_PCT, axis=0)
    Z = StandardScaler().fit_transform(np.clip(Xs, lo, hi))
    pca = PCA(n_components=len(nf)).fit(Z)
    scores = pca.transform(Z)
    R += ["", f"4. PCA (atributos recortados em P{WINSORIZAR_PCT[0]}-P{WINSORIZAR_PCT[1]} e padronizados)",
          "Variância explicada: " + " ".join(
              f"PC{i + 1}={100 * v:.1f}%" for i, v in enumerate(pca.explained_variance_ratio_)),
          "Cargas (linhas = PC; colunas = atributos):",
          " " * 6 + " ".join(f"{n:>11s}" for n in nf)]
    for i, comp in enumerate(pca.components_[:4]):
        R.append(f"PC{i + 1:<4d}" + " ".join(f"{v:11.2f}" for v in comp))

    km = KMeans(n_clusters=ncl, n_init=5, random_state=SEMENTE).fit(scores)
    ari = adjusted_rand_score(ys, km.labels_)
    nmi = normalized_mutual_info_score(ys, km.labels_)
    cont = np.zeros((ncl, ncl))
    for k, c in zip(km.labels_, ys):
        cont[k, c] += 1
    with (PASTA_RESULTADOS / "exploratoria_kmeans_x_classes.csv").open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["cluster"] + nomes)
        for k in range(ncl):
            w.writerow([k] + [f"{100 * v / max(cont[k].sum(), 1):.1f}" for v in cont[k]])
    R += ["", f"5. K-MEANS (k = {ncl}) sobre os componentes principais",
          f"ARI contra a litologia = {ari:.3f} | NMI = {nmi:.3f}",
          "(valores baixos indicam que os grupos espectrais não coincidem com as "
          "unidades do mapa; tabela completa em exploratoria_kmeans_x_classes.csv)"]

    plt = obter_pyplot()
    if plt is not None:
        cores = plt.get_cmap("tab10")(np.arange(ncl))
        ver = _subamostrar(np.arange(len(ys)), 20_000, rng)
        fig, ax = plt.subplots(figsize=(7, 6))
        for c in range(ncl):
            m = ver[ys[ver] == c]
            ax.scatter(scores[m, 0], scores[m, 1], s=2, color=cores[c],
                       label=f"{c} {nomes[c]}")
        ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
        ax.legend(fontsize=7, markerscale=4, loc="center left", bbox_to_anchor=(1, 0.5))
        ax.set_title("PCA dos atributos geofísicos (cor = classe litológica)")
        fig.savefig(PASTA_RESULTADOS / "exploratoria_pca.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(nf)), nf, rotation=45, ha="right")
        ax.set_yticks(range(len(nf)), nf)
        for i in range(len(nf)):
            for k in range(len(nf)):
                ax.text(k, i, f"{corr[i, k]:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8)
        ax.set_title("Correlação entre atributos")
        fig.savefig(PASTA_RESULTADOS / "exploratoria_correlacao.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fig, eixos = plt.subplots(2, 4, figsize=(15, 7))
        for j, ax in enumerate(eixos.ravel()[:len(nf)]):
            ax.boxplot([Xs[ys == c, j] for c in range(ncl)], showfliers=False)
            ax.set_title(nf[j], fontsize=9)
            ax.set_xticks(range(1, ncl + 1), [str(c) for c in range(ncl)], fontsize=7)
        for ax in eixos.ravel()[len(nf):]:
            ax.axis("off")
        fig.suptitle("Atributos por classe litológica (código da classe no eixo X)")
        fig.savefig(PASTA_RESULTADOS / "exploratoria_boxplots.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    salvar_relatorio("exploratoria_relatorio.txt", R)


# ======================================================================
# ETAPA 9 - BASELINE: VALIDAÇÃO POR BLOCOS ESPACIAIS x DIVISÃO ALEATÓRIA
# ----------------------------------------------------------------------
# Random Forest (e regressão logística de referência) com os 7 atributos.
#  - Validação por blocos: a área é dividida em blocos de BLOCO_KM; cada
#    dobra testa em blocos inteiros que o modelo nunca viu, e uma faixa de
#    BUFFER_KM ao redor do teste é excluída do treino (autocorrelação espacial).
#  - Divisão aleatória: pixels sorteados (estratificado). A diferença entre as
#    duas mede o "ganho ilusório" causado pelo vazamento espacial.
# Treino e teste usam só células com medida direta.
# ======================================================================

def _atribuir_dobras(idx, y, n_classes, rng):
    """
    Sorteia a dobra de cada bloco espacial. Entre 300 sorteios, escolhe o que
    melhor garante representação de TODAS as classes em TODAS as dobras.
    """
    b = max(1, int(round(BLOCO_KM * 1000 / DX)))
    nbx = int(math.ceil(NX / b))
    nby = int(math.ceil(NY / b))
    bloco_grade = (np.arange(NY)[:, None] // b) * nbx + (np.arange(NX)[None, :] // b)
    bloco_amostra = bloco_grade.ravel()[idx]
    melhor_score, melhor = -1.0, None
    for _ in range(300):
        fb = rng.permutation(nbx * nby) % N_DOBRAS
        cont = np.bincount(fb[bloco_amostra] * n_classes + y,
                           minlength=N_DOBRAS * n_classes).reshape(N_DOBRAS, n_classes)
        total = cont.sum(axis=0)
        ok = total > 0
        score = float((cont[:, ok] / total[ok]).min())
        if score > melhor_score:
            melhor_score, melhor = score, fb
    return melhor[bloco_grade].astype(np.int8), melhor_score, (nby, nbx, b)


def _criar_modelo(nome):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import RobustScaler
    if nome == "RF":
        return RandomForestClassifier(n_estimators=N_ARVORES, min_samples_leaf=5,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=SEMENTE)
    return make_pipeline(RobustScaler(),
                         LogisticRegression(max_iter=300, class_weight="balanced"))


def etapa_baseline():
    importar("sklearn", "conda install -c conda-forge scikit-learn")
    ndimage = importar("scipy.ndimage", "conda install -c conda-forge scipy")
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import StratifiedKFold

    idx, X, y, nomes = _carregar_amostras()
    ncl = len(nomes)
    Xm = _transformar(X)
    nf = _nomes_features()
    rng = np.random.default_rng(SEMENTE)

    fold_grade, score_dobras, (nby, nbx, b) = _atribuir_dobras(idx, y, ncl, rng)
    fold_amostra = fold_grade.ravel()[idx]
    buffer_cel = BUFFER_KM * 1000 / DX

    resultados = []
    conf = {m: np.zeros((ncl, ncl)) for m in MODELOS}
    importancias = []

    def avaliar(esquema, f, i_treino, i_teste):
        i_treino = _subamostrar(i_treino, N_TREINO_MAX, rng)
        i_teste = _subamostrar(i_teste, N_TESTE_MAX, rng)
        classes_teste = np.unique(y[i_teste])
        for nome_modelo in MODELOS:
            modelo = _criar_modelo(nome_modelo)
            modelo.fit(Xm[i_treino], y[i_treino])
            pred = modelo.predict(Xm[i_teste])
            f1 = f1_score(y[i_teste], pred, labels=classes_teste,
                          average="macro", zero_division=0)
            ba = balanced_accuracy_score(y[i_teste], pred)
            resultados.append(dict(
                esquema=esquema, dobra=f + 1, modelo=nome_modelo,
                f1_macro=f1, acc_balanceada=ba, n_treino=len(i_treino),
                n_teste=len(i_teste), classes_no_treino=len(np.unique(y[i_treino])),
                classes_no_teste=len(classes_teste)))
            print(f"  [{esquema:9s}] dobra {f + 1} {nome_modelo:5s} "
                  f"F1 macro={f1:.3f} | acc. balanceada={ba:.3f}")
            if esquema == "blocos":
                conf[nome_modelo] += confusion_matrix(y[i_teste], pred,
                                                      labels=np.arange(ncl))
                if nome_modelo == "RF":
                    importancias.append(modelo.feature_importances_)

    print("Validação por blocos espaciais...")
    for f in range(N_DOBRAS):
        dist = ndimage.distance_transform_edt(fold_grade != f)
        d_amostra = dist.ravel()[idx]
        i_teste = np.flatnonzero(fold_amostra == f)
        i_treino = np.flatnonzero((fold_amostra != f) & (d_amostra >= buffer_cel))
        avaliar("blocos", f, i_treino, i_teste)

    print("Divisão aleatória de pixels...")
    skf = StratifiedKFold(n_splits=N_DOBRAS, shuffle=True, random_state=SEMENTE)
    for f, (i_tr, i_te) in enumerate(skf.split(np.zeros(len(y)), y)):
        avaliar("aleatoria", f, i_tr, i_te)

    with (PASTA_RESULTADOS / "baseline_resultados.csv").open(
            "w", newline="", encoding="utf-8") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(resultados[0]), delimiter=";")
        w.writeheader()
        w.writerows(resultados)

    def media_dp(esquema, modelo, chave):
        v = [r[chave] for r in resultados if r["esquema"] == esquema and r["modelo"] == modelo]
        return float(np.mean(v)), float(np.std(v))

    R = ["BASELINE - VALIDAÇÃO POR BLOCOS ESPACIAIS x DIVISÃO ALEATÓRIA",
         f"Células usadas: {len(y):,} | atributos: {', '.join(nf)}",
         f"Blocos de {BLOCO_KM:g} km ({nby} x {nbx} = {nby * nbx} blocos) | "
         f"{N_DOBRAS} dobras | faixa de exclusão do treino: {BUFFER_KM:g} km",
         f"Menor fração de uma classe em uma dobra (sorteio dos blocos): "
         f"{100 * score_dobras:.1f}%",
         f"Treino até {N_TREINO_MAX:,} e teste até {N_TESTE_MAX:,} células por dobra; "
         f"RF com {N_ARVORES} árvores", "",
         f"{'modelo':6s} {'validação':10s} {'F1 macro':>16s} {'acc. balanceada':>18s}"]
    for modelo in MODELOS:
        for esquema in ("blocos", "aleatoria"):
            f1m, f1s = media_dp(esquema, modelo, "f1_macro")
            bam, bas = media_dp(esquema, modelo, "acc_balanceada")
            R.append(f"{modelo:6s} {esquema:10s} {f1m:8.3f} ± {f1s:.3f} "
                     f"{bam:10.3f} ± {bas:.3f}")
    R.append("")
    for modelo in MODELOS:
        g = (media_dp("aleatoria", modelo, "f1_macro")[0]
             - media_dp("blocos", modelo, "f1_macro")[0])
        R.append(f"Ganho ilusório da divisão aleatória ({modelo}, F1 macro): {g:+.3f}")

    sem_classe = [r for r in resultados
                  if r["esquema"] == "blocos" and r["modelo"] == "RF"
                  and r["classes_no_treino"] < ncl]
    if sem_classe:
        R.append("ATENÇÃO: dobras de blocos com classe ausente no treino: "
                 + ", ".join(str(r["dobra"]) for r in sem_classe))

    cm = conf["RF"]
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    R += ["", "REVOCAÇÃO POR CLASSE (RF, blocos espaciais, dobras somadas)"]
    for c in range(ncl):
        R.append(f"  {c} {nomes[c]:20s} {100 * rec[c]:5.1f}%  (n={int(cm[c].sum()):,})")
    imp = np.mean(importancias, axis=0)
    R += ["", "IMPORTÂNCIA DOS ATRIBUTOS (RF, impureza média; o SHAP virá depois)"]
    for j in np.argsort(imp)[::-1]:
        R.append(f"  {nf[j]:11s} {100 * imp[j]:5.1f}%")

    with (PASTA_RESULTADOS / "baseline_matriz_confusao_RF.csv").open(
            "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv, delimiter=";")
        w.writerow(["verdadeira\\prevista"] + nomes)
        for c in range(ncl):
            w.writerow([nomes[c]] + [f"{100 * v / max(cm[c].sum(), 1):.1f}" for v in cm[c]])

    plt = obter_pyplot()
    if plt is not None:
        from matplotlib.colors import ListedColormap
        fig, ax = plt.subplots(figsize=(6, 11))
        im = ax.imshow(fold_grade, origin="lower", extent=(X0, X1, Y0, Y1),
                       cmap=ListedColormap(plt.get_cmap("tab10")(np.arange(N_DOBRAS))),
                       vmin=-0.5, vmax=N_DOBRAS - 0.5, interpolation="nearest")
        fig.colorbar(im, ax=ax, shrink=0.5, ticks=range(N_DOBRAS),
                     label="dobra (teste)")
        ax.set_title(f"Blocos espaciais de {BLOCO_KM:g} km e dobras")
        ax.set_xlabel("X (m, UTM 22S)")
        ax.set_ylabel("Y (m, UTM 22S)")
        fig.savefig(PASTA_RESULTADOS / "baseline_mapa_dobras.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fig, eixos = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
        largura = 0.35
        for ax, chave, tit in ((eixos[0], "f1_macro", "F1 macro"),
                               (eixos[1], "acc_balanceada", "Acurácia balanceada")):
            for k, esquema in enumerate(("blocos", "aleatoria")):
                valores = [media_dp(esquema, m, chave) for m in MODELOS]
                ax.bar(np.arange(len(MODELOS)) + (k - 0.5) * largura,
                       [v[0] for v in valores], largura,
                       yerr=[v[1] for v in valores], capsize=3,
                       label="blocos espaciais" if esquema == "blocos" else "aleatória")
            ax.set_xticks(range(len(MODELOS)), MODELOS)
            ax.set_title(tit)
            ax.set_ylim(0, 1)
        eixos[0].legend()
        fig.savefig(PASTA_RESULTADOS / "baseline_comparacao.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 6))
        mat = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(ncl), [str(c) for c in range(ncl)])
        ax.set_yticks(range(ncl), [f"{c} {n}" for c, n in enumerate(nomes)], fontsize=7)
        ax.set_xlabel("classe prevista")
        fig.colorbar(im, ax=ax, shrink=0.8, label="fração da classe verdadeira")
        ax.set_title("Matriz de confusão - RF, blocos espaciais")
        fig.savefig(PASTA_RESULTADOS / "baseline_matriz_confusao_RF.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    salvar_relatorio("baseline_relatorio.txt", R)


# ======================================================================
# ETAPA 10 - EXPORTAR A PARTIÇÃO EM BLOCOS ESPACIAIS
# ----------------------------------------------------------------------
# Grava a partição usada na validação (a mesma da etapa 'baseline': mesma
# semente e mesmos blocos) em grade/dobras_blocos.npz, para ser reutilizada
# pela CNN e compartilhada com os colegas do bloco E (mesma grade, mesma
# partição). Contém a dobra de cada célula (0 a N_DOBRAS-1) e os parâmetros.
# ======================================================================

def etapa_dobras():
    idx, X, y, nomes = _carregar_amostras()
    ncl = len(nomes)
    rng = np.random.default_rng(SEMENTE)
    fold_grade, score, (nby, nbx, b) = _atribuir_dobras(idx, y, ncl, rng)
    fold_amostra = fold_grade.ravel()[idx]

    np.savez_compressed(PASTA_GRADE / "dobras_blocos.npz", dobras=fold_grade,
                        bloco_km=BLOCO_KM, buffer_km=BUFFER_KM,
                        n_dobras=N_DOBRAS, semente=SEMENTE, celula=DX,
                        x0=X0, y0=Y0, crs=CRS_PROJETO)

    R = ["PARTIÇÃO EM BLOCOS ESPACIAIS (arquivo: grade/dobras_blocos.npz)",
         f"Grade {DX:g} m | {CRS_PROJETO} | origem X0={X0:.0f} Y0={Y0:.0f} | "
         f"{NX} x {NY} células",
         f"Blocos de {BLOCO_KM:g} km ({nby} x {nbx}) | {N_DOBRAS} dobras | "
         f"faixa de exclusão do treino: {BUFFER_KM:g} km | semente {SEMENTE}",
         f"Menor fração de uma classe em uma dobra: {100 * score:.1f}%", "",
         "CÉLULAS DE TESTE POR DOBRA E CLASSE (células com medida direta + rótulo)",
         f"{'classe':20s} " + " ".join(f"{'dobra ' + str(f + 1):>10s}"
                                       for f in range(N_DOBRAS))]
    cont = np.bincount(fold_amostra.astype(np.int64) * ncl + y,
                       minlength=N_DOBRAS * ncl).reshape(N_DOBRAS, ncl)
    for c in range(ncl):
        R.append(f"{nomes[c]:20s} " + " ".join(f"{cont[f, c]:10,d}"
                                               for f in range(N_DOBRAS)))
    R += ["", "Como usar em outro programa:",
          "  d = np.load('grade/dobras_blocos.npz'); dobras = d['dobras']",
          "  # dobras[j, i] = dobra da célula (linha j = Y, coluna i = X)"]
    salvar_relatorio("dobras_relatorio.txt", R)


# ======================================================================
# 3. PRINCIPAL
# ======================================================================

# nome na linha de comando -> (função, descrição)
ETAPAS = {
    "auditoria": (etapa_auditoria, "confere a associação Mag x Gama por fiducial"),
    "espacial": (etapa_espacial, "extensão, espaçamentos, direção e mapa de voo"),
    "qualidade": (etapa_qualidade, "perfil das colunas e teste MAGIGRF"),
    "grade": (etapa_grade, "grade comum de 125 m (K, eU, eTh, CT, MAGIGRF)"),
    "atributos": (etapa_atributos, "ASA e inclinação (Tilt) do campo magnético"),
    "geologia": (etapa_geologia, "resumo das unidades do mapa geológico"),
    "rotulos": (etapa_rotulos, "classes litológicas rasterizadas na grade"),
    "exploratoria": (etapa_exploratoria, "estatísticas por classe, PCA e K-means"),
    "baseline": (etapa_baseline, "Random Forest: blocos espaciais x divisão aleatória"),
    "dobras": (etapa_dobras, "exporta a partição em blocos espaciais"),
}


def mostrar_menu():
    print(__doc__.split("ETAPAS")[0].strip())
    print("\nEtapas disponíveis:")
    for nome, (_f, desc) in ETAPAS.items():
        print(f"  {nome:10s} {desc}")
    print("\nExemplos:\n  python pipeline_carajas.py auditoria\n"
          "  python pipeline_carajas.py grade geologia rotulos\n"
          "  python pipeline_carajas.py todas")


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help", "ajuda"):
        mostrar_menu()
        return 0
    escolhidas = list(ETAPAS) if args == ["todas"] else args
    invalidas = [a for a in escolhidas if a not in ETAPAS]
    if invalidas:
        print(f"Etapa(s) desconhecida(s): {invalidas}\n")
        mostrar_menu()
        return 1

    for pasta in (PASTA_RESULTADOS, PASTA_GRADE, PASTA_GEOLOGIA):
        pasta.mkdir(exist_ok=True)

    for nome in escolhidas:
        funcao, desc = ETAPAS[nome]
        titulo(f"ETAPA: {nome} - {desc}")
        t0 = time.time()
        funcao()
        print(f"\n[{nome}] concluída em {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())