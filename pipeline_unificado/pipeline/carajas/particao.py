"""Etapa 03 · Partição: validação cruzada espacial em k folds por blocos quadrados, com faixa de exclusão."""
import math

import numpy as np
from scipy import ndimage

from .atributos import buffer_km, carregar_amostras
from .dados import grade
from .util import log, registrar, rng_para, salvar_texto


def atribuir_folds(G, idx, y, ncl, bloco_km, k, sorteios, rng):
    """Sorteia o fold de cada bloco; entre `sorteios` sorteios guarda o que maximiza a menor fração
    de cada classe em cada fold (mesmo critério do E1)."""
    b = max(1, int(round(bloco_km * 1000 / G["dx"])))
    nbx, nby = math.ceil(G["nx"] / b), math.ceil(G["ny"] / b)
    bloco_grade = (np.arange(G["ny"])[:, None] // b) * nbx + (np.arange(G["nx"])[None, :] // b)
    bloco_am = bloco_grade.ravel()[idx]
    # só blocos que contêm amostras entram no sorteio (evita folds vazios com blocos grandes)
    blocos_uso = np.unique(bloco_am)
    melhor_s, melhor = -1.0, None
    for _ in range(sorteios):
        fb = np.full(nbx * nby, -1, dtype=np.int64)
        fb[blocos_uso] = rng.permutation(len(blocos_uso)) % k
        cont = np.bincount(fb[bloco_am] * ncl + y, minlength=k * ncl).reshape(k, ncl)
        tot = cont.sum(axis=0)
        s = float((cont[:, tot > 0] / tot[tot > 0]).min())
        if s > melhor_s:
            melhor_s, melhor = s, fb
    fg = melhor[bloco_grade].astype(np.int8)
    return fg, melhor_s, len(blocos_uso)


def carregar_folds(cfg, bloco_km):
    z = np.load(cfg["caminhos"]["cache"] / f"folds_{int(bloco_km)}km.npz")
    return z["fold_grade"], z["fold_amostra"]


def distancias_fold(fold_grade, G):
    """Distância (km) de cada célula ao fold f, para cada f (lista de grades)."""
    k = int(fold_grade.max()) + 1
    return [ndimage.distance_transform_edt(fold_grade != f) * G["dx"] / 1000 for f in range(k)]


def treino_teste(fold_amostra, dist_f_am, f, buf, excluir=()):
    """Posições de teste (fold f) e de treino (fora de f e dos folds em `excluir`, e a >= buf km deles)."""
    te = np.flatnonzero(fold_amostra == f)
    ok = (fold_amostra != f) & (dist_f_am[f] >= buf)
    for e in excluir:
        ok &= (fold_amostra != e) & (dist_f_am[e] >= buf)
    return np.flatnonzero(ok), te


def etapa03(cfg, blocos=None):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    idx, y = A["idx"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    k = int(cfg["particao"]["k_folds"])
    buf = buffer_km(cfg, G)
    R = ["ETAPA 03 · PARTIÇÃO ESPACIAL", f"k = {k} folds | faixa de exclusão {buf:.2f} km | melhor de {cfg['particao']['sorteios']} sorteios", ""]
    linhas = []
    for b in (blocos or cfg["particao"]["blocos_km"]):
        rng = rng_para(cfg, "folds", int(b))
        fg, score, nb = atribuir_folds(G, idx, y, ncl, b, k, int(cfg["particao"]["sorteios"]), rng)
        fa = fg.ravel()[idx]
        dist = distancias_fold(fg, G)
        dist_am = np.array([d.ravel()[idx] for d in dist], dtype=np.float32)
        np.savez_compressed(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz", fold_grade=fg, fold_amostra=fa, dist_amostra_km=dist_am)
        R.append(f"Blocos de {b} km: {nb} blocos com amostras | menor fração de uma classe num fold = {score:.3f}")
        for f in range(k):
            tr, te = treino_teste(fa, dist_am, f, buf)
            cls = np.bincount(y[te], minlength=ncl)
            R.append(f"   fold {f}: teste {len(te):>8,} ({100 * len(te) / len(y):4.1f}%) | treino {len(tr):>8,} ({100 * len(tr) / len(y):4.1f}%) "
                     f"| faixa {len(y) - len(te) - len(tr):>8,} | classes ausentes no teste: {[cfg['dados']['classes'][c] for c in np.flatnonzero(cls == 0)] or '-'}")
            linhas += [dict(etapa="03", bloco_km=b, fold=f, metrica="n_teste", valor=len(te)), dict(etapa="03", bloco_km=b, fold=f, metrica="n_treino", valor=len(tr))]
        linhas.append(dict(etapa="03", bloco_km=b, metrica="score_equilibrio", valor=score))
        registrar(cfg, linhas, etapa="03", bloco_km=b)
        linhas = []
    salvar_texto(cfg, "03_particao.txt", R)
    log("\n".join(R))
