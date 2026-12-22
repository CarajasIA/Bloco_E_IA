#!/usr/bin/env python3
"""
Auditoria de integração Magnetometria x Gamaespectrometria (levantamento 1125).

Entradas:
    entradas/1125_GamaLine.XYZ
    entradas/1125_MagLine.XYZ

Saídas (em resultados/):
    relatorio_integracao.txt
    maiores_erros.csv
    duplicatas_magnetometria.csv
    gama_sem_correspondencia.csv

Dependência: numpy

Decisões metodológicas:
  * Pareamento por (Flight, Line, FIDUCIAL) — nunca pela ordem dos registros.
  * Magnetometria: apenas fiduciais inteiros (a gama é amostrada em 1 Hz).
  * Fiduciais magnéticos duplicados: a primeira ocorrência é usada no
    pareamento; todas as ocorrências são exportadas para inspeção.
  * Estatísticas calculadas somente sobre correspondências únicas, em dois
    cenários: (A) todas as únicas; (B) excluindo fiduciais com duplicata.
  * Coordenadas originais não são alteradas. O CRS ainda NÃO está confirmado;
    as unidades dos erros são as unidades das colunas X/Y do arquivo.
"""

from __future__ import annotations

import csv
import heapq
import itertools
import math
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path

import numpy as np


# ----------------------------------------------------------------------
# CONFIGURAÇÃO
# ----------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent   # raiz do projeto (E1/); o script está em E1/scripts/
PASTA_ENTRADAS = BASE_DIR / "entradas"
PASTA_RESULTADOS = BASE_DIR / "resultados" / "auditoria"

ARQUIVO_GAMA = PASTA_ENTRADAS / "1125_GamaLine.XYZ"
ARQUIVO_MAG = PASTA_ENTRADAS / "1125_MagLine.XYZ"

N_MAIORES_ERROS = 20
TOL_FIDUCIAL_INTEIRO = 1e-6     # |fid - round(fid)| para considerar inteiro
CASAS_FIDUCIAL = 4              # arredondamento da chave de pareamento
TOL_COORD_DUPLICATA = 1e-3      # distância (unid. de X/Y) p/ duplicata "idêntica"
BUFFER_LEITURA = 1 << 20        # 1 MiB
LIMIARES_ERRO = (1.0, 10.0, 100.0, 1000.0)

# Valores obtidos na análise anterior (para conferência automática).
REFERENCIA = {
    "Registros gama": 2_728_501,
    "Registros magnéticos com fiducial inteiro": 2_731_713,
    "Duplicatas magnéticas": 4_390,
    "Fiduciais magnéticos únicos": 2_727_323,
    "Fiduciais gama sem correspondência": 1_178,
}


# ----------------------------------------------------------------------
# LEITURA SEQUENCIAL
# ----------------------------------------------------------------------

@dataclass
class Bloco:
    voo: str
    linha: str
    registros: list            # (fiducial, x, y, numero_linha_arquivo)
    n_lidos: int = 0           # registros numéricos válidos
    n_invalidos: int = 0       # linhas de dados ilegíveis / não finitas
    n_nao_inteiros: int = 0    # fiduciais não inteiros descartados


def iterar_blocos(caminho: Path, apenas_inteiros: bool):
    """
    Gera um Bloco por linha de voo, lendo o arquivo sequencialmente.
    Só X, Y e FIDUCIAL (3 primeiras colunas) são convertidos.
    """
    voo = None
    linha = None
    regs: list = []
    n_lidos = n_inv = n_ni = 0

    with caminho.open("r", errors="replace", buffering=BUFFER_LEITURA) as f:
        for n, bruto in enumerate(f, start=1):
            texto = bruto.strip()
            if not texto:
                continue

            if texto[0] in "0123456789-+.":
                if linha is None:
                    continue
                campos = texto.split(None, 3)
                try:
                    x = float(campos[0])
                    y = float(campos[1])
                    fid = float(campos[2])
                except (ValueError, IndexError):
                    n_inv += 1
                    continue
                if not (math.isfinite(x) and math.isfinite(y)
                        and math.isfinite(fid)):
                    n_inv += 1
                    continue
                n_lidos += 1
                if apenas_inteiros and abs(fid - round(fid)) > TOL_FIDUCIAL_INTEIRO:
                    n_ni += 1
                    continue
                regs.append((fid, x, y, n))
                continue

            # Cabeçalho ou comentário
            partes = texto.lstrip("/ \t").split()
            if not partes:
                continue
            rotulo = partes[0].lower().rstrip(":")

            if rotulo in ("flight", "line"):
                if linha is not None:
                    yield Bloco(voo, linha, regs, n_lidos, n_inv, n_ni)
                    linha = None
                    regs = []
                    n_lidos = n_inv = n_ni = 0
                valor = partes[1] if len(partes) > 1 else "?"
                if rotulo == "flight":
                    voo = valor
                else:
                    linha = valor

    if linha is not None:
        yield Bloco(voo, linha, regs, n_lidos, n_inv, n_ni)


# ----------------------------------------------------------------------
# ACUMULADORES
# ----------------------------------------------------------------------

@dataclass
class Acum:
    # Gama
    gama_lidos: int = 0
    gama_invalidos: int = 0
    gama_nao_inteiros: int = 0
    gama_dup: int = 0
    gama_unicos: int = 0
    # Mag
    mag_lidos: int = 0
    mag_invalidos: int = 0
    mag_nao_inteiros: int = 0
    mag_int: int = 0
    mag_dup: int = 0
    mag_unicos: int = 0
    # Pareamento
    casados: int = 0
    mag_sem_gama: int = 0
    gama_sem_mag: int = 0
    gama_sem_mag_por_linha: Counter = field(default_factory=Counter)
    gama_sem_mag_lista: list = field(default_factory=list)
    # Duplicatas
    grupos_dup: int = 0
    grupos_dup_identicos: int = 0
    grupos_dup_conflitantes: int = 0
    grupos_dup_sem_gama: int = 0
    grupos_primeira_mais_proxima: int = 0
    dist_dup: list = field(default_factory=list)
    # Posicionamento
    p_dx: list = field(default_factory=list)
    p_dy: list = field(default_factory=list)
    p_err: list = field(default_factory=list)
    p_amb: list = field(default_factory=list)
    top: list = field(default_factory=list)
    seq_gama: list = field(default_factory=list)
    seq_mag: list = field(default_factory=list)
    divergencias: list = field(default_factory=list)
    blocos: int = 0


def adicionar_top(heap, item, limite):
    if len(heap) < limite:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def chave(fid: float) -> float:
    return round(fid, CASAS_FIDUCIAL)


# ----------------------------------------------------------------------
# PROCESSAMENTO DE UM PAR DE BLOCOS
# ----------------------------------------------------------------------

def processar_par(bg: Bloco, bm: Bloco, ac: Acum, escritor_dup, contador_top):
    # --- Índice gama (primeira ocorrência por fiducial) ---
    indice_gama = {}
    for fid, x, y, _n in bg.registros:
        ch = chave(fid)
        if ch in indice_gama:
            ac.gama_dup += 1
        else:
            indice_gama[ch] = (x, y)
    ac.gama_unicos += len(indice_gama)

    # --- Índice mag (primeira ocorrência + extras) ---
    primeira = {}
    extras = defaultdict(list)
    for fid, x, y, n in bm.registros:
        ch = chave(fid)
        if ch in primeira:
            extras[ch].append((x, y, n))
        else:
            primeira[ch] = (x, y, n)
    ac.mag_int += len(bm.registros)
    ac.mag_unicos += len(primeira)
    ac.mag_dup += sum(len(v) for v in extras.values())

    # --- Duplicatas: exporta todas as ocorrências de cada grupo ---
    for ch, outros in extras.items():
        ocorr = [primeira[ch]] + outros
        xp, yp, _ = ocorr[0]
        g = indice_gama.get(ch)
        dists_prim = [math.hypot(x - xp, y - yp) for x, y, _ in ocorr]
        dists_gama = (
            [math.hypot(x - g[0], y - g[1]) for x, y, _ in ocorr]
            if g is not None else [None] * len(ocorr)
        )

        ac.grupos_dup += 1
        ac.dist_dup.extend(dists_prim[1:])
        if max(dists_prim) <= TOL_COORD_DUPLICATA:
            ac.grupos_dup_identicos += 1
        else:
            ac.grupos_dup_conflitantes += 1
        if g is None:
            ac.grupos_dup_sem_gama += 1
        elif dists_gama[0] <= min(dists_gama) + 1e-12:
            ac.grupos_primeira_mais_proxima += 1

        for i, (x, y, n) in enumerate(ocorr):
            escritor_dup.writerow([
                bm.voo, bm.linha, f"{ch:.4f}", len(ocorr), i + 1, n,
                f"{x:.3f}", f"{y:.3f}", f"{dists_prim[i]:.6f}",
                "" if g is None else f"{g[0]:.3f}",
                "" if g is None else f"{g[1]:.3f}",
                "" if dists_gama[i] is None else f"{dists_gama[i]:.6f}",
            ])

    # --- Pareamento único: primeira ocorrência de cada fiducial mag ---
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
        adicionar_top(
            ac.top,
            (e, next(contador_top), bm.voo, bm.linha, ch, ddx, ddy,
             xg, yg, xm, ym, ch in extras),
            N_MAIORES_ERROS,
        )

    if er_l:
        ac.p_dx.append(np.asarray(dx_l))
        ac.p_dy.append(np.asarray(dy_l))
        ac.p_err.append(np.asarray(er_l))
        ac.p_amb.append(np.asarray(am_l, dtype=bool))

    # --- Fiduciais gama sem correspondência ---
    for ch, (xg, yg) in indice_gama.items():
        if ch not in primeira:
            ac.gama_sem_mag += 1
            ac.gama_sem_mag_por_linha[(bg.voo, bg.linha)] += 1
            ac.gama_sem_mag_lista.append((bg.voo, bg.linha, ch, xg, yg))


# ----------------------------------------------------------------------
# RELATÓRIO
# ----------------------------------------------------------------------

def estatisticas(rel, titulo, dx, dy, err):
    rel(f"\n{titulo}")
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
    pcts = np.percentile(err, [50, 90, 95, 99, 99.9, 100])
    rel("    percentis: " + "  ".join(
        f"P{p}={v:.6f}" for p, v in zip((50, 90, 95, 99, 99.9, 100), pcts)))
    for lim in LIMIARES_ERRO:
        n = int(np.count_nonzero(err > lim))
        rel(f"    erro > {lim:g}: {n:,} ({100 * n / len(err):.4f}%)")


def conferir(rel, nome, obtido):
    ref = REFERENCIA[nome]
    status = "OK" if obtido == ref else "DIVERGE"
    rel(f"  {nome}: obtido={obtido:,} | referência={ref:,} -> {status}")


# ----------------------------------------------------------------------
# PRINCIPAL
# ----------------------------------------------------------------------

def main():
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    for arq in (ARQUIVO_GAMA, ARQUIVO_MAG):
        if not arq.is_file():
            sys.exit(f"ERRO: arquivo não encontrado: {arq}")

    print("Iniciando auditoria de integração (leitura sequencial)...")
    t0 = time.time()
    ac = Acum()
    contador_top = itertools.count()

    caminho_dup = PASTA_RESULTADOS / "duplicatas_magnetometria.csv"
    with caminho_dup.open("w", newline="", encoding="utf-8") as f_dup:
        w_dup = csv.writer(f_dup, delimiter=";")
        w_dup.writerow([
            "flight", "line", "fiducial", "n_ocorrencias", "ocorrencia",
            "linha_arquivo_mag", "x_mag", "y_mag", "dist_ate_primeira",
            "x_gama", "y_gama", "dist_ate_gama",
        ])

        pares = zip_longest(
            iterar_blocos(ARQUIVO_GAMA, apenas_inteiros=False),
            iterar_blocos(ARQUIVO_MAG, apenas_inteiros=True),
            fillvalue=None,
        )

        for bg, bm in pares:
            ac.blocos += 1

            if bg is None or bm is None:
                ac.divergencias.append(
                    f"Quantidade diferente de blocos (bloco {ac.blocos}); "
                    f"processamento interrompido."
                )
                break

            ac.seq_gama.append((bg.voo, bg.linha))
            ac.seq_mag.append((bm.voo, bm.linha))

            ac.gama_lidos += bg.n_lidos
            ac.gama_invalidos += bg.n_invalidos
            ac.gama_nao_inteiros += bg.n_nao_inteiros
            ac.mag_lidos += bm.n_lidos
            ac.mag_invalidos += bm.n_invalidos
            ac.mag_nao_inteiros += bm.n_nao_inteiros

            if (bg.voo, bg.linha) != (bm.voo, bm.linha):
                ac.divergencias.append(
                    f"Bloco {ac.blocos}: Gama=({bg.voo},{bg.linha}) "
                    f"Mag=({bm.voo},{bm.linha})"
                )
                continue

            processar_par(bg, bm, ac, w_dup, contador_top)

            if ac.blocos % 100 == 0:
                print(f"  blocos: {ac.blocos} | pareados: {ac.casados:,} | "
                      f"{time.time() - t0:.0f}s")

    # ---------------- Consolidação ----------------
    if ac.p_err:
        dx = np.concatenate(ac.p_dx)
        dy = np.concatenate(ac.p_dy)
        err = np.concatenate(ac.p_err)
        amb = np.concatenate(ac.p_amb)
    else:
        dx = dy = err = np.array([])
        amb = np.array([], dtype=bool)

    seq_igual = ac.seq_gama == ac.seq_mag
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
    rel(f"Gama: {ARQUIVO_GAMA.name}")
    rel(f"Mag:  {ARQUIVO_MAG.name}")

    rel("\n2. ORGANIZAÇÃO")
    rel(f"Blocos (linhas de voo) processados: {ac.blocos}")
    rel(f"Voos distintos gama/mag: {len(voos_g)} / {len(voos_m)}")
    rel(f"Identificadores de linha gama/mag: {len(lin_g)} / {len(lin_m)}")
    rel(f"Sequência (Flight, Line) idêntica: {'SIM' if seq_igual else 'NÃO'}")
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
    conferir(rel, "Registros gama", ac.gama_unicos + ac.gama_dup)
    conferir(rel, "Registros magnéticos com fiducial inteiro", ac.mag_int)
    conferir(rel, "Duplicatas magnéticas", ac.mag_dup)
    conferir(rel, "Fiduciais magnéticos únicos", ac.mag_unicos)
    conferir(rel, "Fiduciais gama sem correspondência", ac.gama_sem_mag)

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
        rel("Distância entre ocorrência extra e a primeira: "
            f"média={d.mean():.6f}  mediana={np.median(d):.6f}  máx={d.max():.6f}")
    rel("Detalhes: duplicatas_magnetometria.csv")

    rel("\n5. POSICIONAMENTO (unidades de X/Y do arquivo; CRS NÃO confirmado)")
    estatisticas(rel, "Cenário A - todas as correspondências únicas "
                      "(1ª ocorrência mag):", dx, dy, err)
    sel = ~amb
    estatisticas(rel, "Cenário B - únicas, excluindo fiduciais com duplicata mag:",
                 dx[sel], dy[sel], err[sel])

    rel("\n6. FIDUCIAIS GAMA SEM CORRESPONDÊNCIA")
    rel(f"Total: {ac.gama_sem_mag:,} (lista completa em gama_sem_correspondencia.csv)")
    rel("Linhas com mais casos (Flight, Line, n):")
    for (v, l), n in ac.gama_sem_mag_por_linha.most_common(10):
        rel(f"  {v}, {l}: {n}")

    rel("\n7. OBSERVAÇÕES")
    rel("Pareamento por (Flight, Line, FIDUCIAL); nunca pela ordem dos registros.")
    rel("Coordenadas originais inalteradas; nenhuma interpolação realizada.")
    rel("As diferenças só têm significado em metros após confirmar o CRS.")
    rel("Valores de UCOR e demais canais não foram lidos nem filtrados aqui.")

    caminho_rel = PASTA_RESULTADOS / "relatorio_integracao.txt"
    caminho_rel.write_text("\n".join(R) + "\n", encoding="utf-8")

    # ---------------- CSVs ----------------
    caminho_top = PASTA_RESULTADOS / "maiores_erros.csv"
    with caminho_top.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["erro_horizontal", "flight", "line", "fiducial",
                    "delta_x", "delta_y", "x_gama", "y_gama",
                    "x_mag", "y_mag", "fiducial_duplicado_na_mag"])
        for (e, _c, v, l, ch, ddx, ddy, xg, yg, xm, ym, amb_f) in sorted(
                ac.top, reverse=True):
            w.writerow([f"{e:.6f}", v, l, f"{ch:.4f}", f"{ddx:.6f}",
                        f"{ddy:.6f}", f"{xg:.3f}", f"{yg:.3f}",
                        f"{xm:.3f}", f"{ym:.3f}", int(amb_f)])

    caminho_gsm = PASTA_RESULTADOS / "gama_sem_correspondencia.csv"
    with caminho_gsm.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["flight", "line", "fiducial", "x_gama", "y_gama"])
        for v, l, ch, xg, yg in ac.gama_sem_mag_lista:
            w.writerow([v, l, f"{ch:.4f}", f"{xg:.3f}", f"{yg:.3f}"])

    print("\n".join(R))
    print(f"\nTempo total: {time.time() - t0:.0f} s")
    print("Arquivos gerados em:", PASTA_RESULTADOS)


if __name__ == "__main__":
    main()