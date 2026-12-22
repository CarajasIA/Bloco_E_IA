"""Etapa 10 · Divisão ALEATÓRIA de células (80/20 estratificada, 5 repetições = StratifiedKFold k=5),
ao lado da CV espacial por blocos, para medir o ganho ilusório que a autocorrelação espacial produz
(exigência 4 do protocolo comum do enunciado).

Mesmo tamanho de treino (n_treino células, sorteadas dentro dos 80%), mesmos hiperparâmetros e sem faixa
de exclusão: só muda a forma de separar treino e teste. O ganho ilusório é F1(aleatória) − F1(blocos)."""
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .atributos import carregar_amostras
from .avaliacao import metricas_fold, ms
from .dados import grade
from .modelos import ajustar_prever, coordenadas, entradas
from .util import log, registrar, rng_para, salvar_texto, subamostrar


def particao_aleatoria(cfg, y):
    """Fold aleatório (0..k-1) de cada amostra; estratificado por classe; versionado em cache/folds_aleatoria.npz."""
    k = int(cfg["particao"]["k_folds"])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(cfg["semente"]))
    fa = np.full(len(y), -1, dtype=np.int8)
    for f, (_, te) in enumerate(skf.split(np.zeros(len(y)), y)):
        fa[te] = f
    np.savez_compressed(cfg["caminhos"]["cache"] / "folds_aleatoria.npz", fold_amostra=fa)
    return fa


def etapa10(cfg, modelos=("RF", "XGB", "VIZINHO")):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    y = A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    coords = coordenadas(A, G)
    fa = particao_aleatoria(cfg, y)
    k = int(fa.max()) + 1
    res = {}
    for nome in modelos:
        M = entradas(nome, A, coords)
        proba = np.full((len(y), ncl), np.nan, dtype=np.float32)
        linhas = []
        for f in range(k):
            te = np.flatnonzero(fa == f)
            tr = np.flatnonzero(fa != f)
            itr = tr if nome == "VIZINHO" else subamostrar(tr, cfg["modelos"]["n_treino"], rng_para(cfg, "aleatoria", f))
            proba[te], _ = ajustar_prever(nome, cfg, M[itr], y[itr], M[te], ncl)
            met, f1c = metricas_fold(y[te], proba[te], ncl)
            res.setdefault(nome, []).append(met)
            for chave, v in met.items():
                linhas.append(dict(etapa="10", modelo=nome, bloco_km="aleatoria", fold=f, metrica=chave, valor=v))
            for c, v in zip(cfg["dados"]["classes"], f1c):
                linhas.append(dict(etapa="10", modelo=nome, bloco_km="aleatoria", fold=f, metrica="f1_classe", classe=c, valor=float(v)))
            log(f"   {nome} | aleatória | fold {f}: treino {len(itr):,} teste {len(te):,} | F1 {met['f1_macro']:.3f}")
        for chave in ("f1_macro", "acc_balanceada"):
            mu, sd = ms([d[chave] for d in res[nome]])
            linhas += [dict(etapa="10", modelo=nome, bloco_km="aleatoria", fold="media", metrica=chave, valor=mu),
                       dict(etapa="10", modelo=nome, bloco_km="aleatoria", fold="desvio", metrica=chave, valor=sd)]
        registrar(cfg, linhas, etapa="10", modelo=nome)
        np.savez_compressed(cfg["caminhos"]["cache"] / f"oof_{nome}_aleatoria.npz", proba=proba.astype(np.float16), fold=fa)

    # comparação com a CV por blocos (tabela da etapa 05)
    from .figuras import ler_tabela
    T = ler_tabela(cfg)
    blocos = {}
    for r in T:
        if r["etapa"] == "05" and r["metrica"] == "f1_macro" and r["fold"] in ("media", "desvio"):
            blocos.setdefault((r["modelo"], int(r["bloco_km"])), {})[r["fold"]] = float(r["valor"])
    R = ["ETAPA 10 · DIVISÃO ALEATÓRIA × CV ESPACIAL (ganho ilusório)",
         f"Aleatória: StratifiedKFold k={k} (cada repetição = 80% treino / 20% teste, estratificada por classe), sem faixa de exclusão;",
         f"treino de {cfg['modelos']['n_treino']:,} células sorteadas nos 80% (o vizinho mais próximo usa todos os 80%). Partição em cache/folds_aleatoria.npz.",
         "", f"{'modelo':9s} {'aleatória':>15s} " + " ".join(f"{str(b) + ' km':>15s}" for b in cfg["particao"]["blocos_km"])
         + "   ganho ilusório (aleatória − bloco)"]
    linhas = []
    for nome in modelos:
        mu, sd = ms([d["f1_macro"] for d in res[nome]])
        cols, ganhos = [], []
        for b in cfg["particao"]["blocos_km"]:
            d = blocos.get((nome, b))
            if d:
                cols.append(f"{d['media']:7.3f} ± {d['desvio']:5.3f}")
                ganhos.append(f"{b} km {mu - d['media']:+.3f}")
                linhas.append(dict(etapa="10_ganho", modelo=nome, bloco_km=b, metrica="ganho_ilusorio_f1", valor=mu - d["media"]))
            else:
                cols.append(f"{'–':>15s}")
        R.append(f"{nome:9s} {mu:7.3f} ± {sd:5.3f} " + " ".join(cols) + "   " + "; ".join(ganhos))
    registrar(cfg, linhas, etapa="10_ganho")
    R += ["", "Leitura: com a divisão aleatória, vizinhas quase idênticas da mesma unidade caem no treino e no teste; o F1 mede",
          "interpolação, não generalização para áreas novas. O vizinho mais próximo (sem geofísica) mostra o caso extremo."]
    salvar_texto(cfg, "10_aleatoria.txt", R)
    log("\n".join(R))
