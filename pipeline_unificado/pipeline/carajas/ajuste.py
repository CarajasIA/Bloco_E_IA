"""Etapa 04b · Ajuste de hiperparâmetros por busca aleatória ANINHADA em blocos espaciais.

Para cada fold externo f (teste honesto, nunca usado na escolha):
  - validação interna = um (ou mais) dos outros folds, v;
  - treino interno = células fora de f e de v, a pelo menos `buffer` km de ambos;
  - cada configuração é treinada no treino interno e pontuada (F1 macro) em v;
  - a melhor configuração (média sobre os v) é retreinada na MESMA amostra de treino externa
    usada pelo modelo padrão (etapa 04) e avaliada no fold f.
O ganho honesto é a diferença pareada, por fold externo, entre o modelo ajustado e o padrão (etapa 05)."""
import json
import time

import numpy as np

from .atributos import buffer_km, carregar_amostras
from .avaliacao import f1m
from .dados import grade
from .modelos import ajustar_prever, etapa04
from .particao import carregar_folds, treino_teste
from .util import log, registrar, rng_para, salvar_texto, subamostrar


def sortear_configs(nome, n, rng, cfg):
    out = []
    for _ in range(n):
        if nome == "XGB":
            out.append(dict(
                n_estimators=int(cfg["ajuste"]["xgb_n_estimators_max"]),
                early_stopping_rounds=int(cfg["ajuste"]["xgb_parada_antecipada"]),
                max_depth=int(rng.integers(3, 11)),
                learning_rate=float(10 ** rng.uniform(np.log10(0.02), np.log10(0.2))),
                subsample=float(rng.uniform(0.5, 1.0)),
                colsample_bytree=float(rng.uniform(0.3, 1.0)),
                min_child_weight=float(10 ** rng.uniform(0, 2)),
                reg_lambda=float(10 ** rng.uniform(-1, 1.5)),
                reg_alpha=float(10 ** rng.uniform(-3, 0.5)),
            ))
        else:
            out.append(dict(
                max_features=[ "sqrt", "log2", 0.2, 0.33, 0.5][int(rng.integers(0, 5))],
                min_samples_leaf=int(round(10 ** rng.uniform(0, np.log10(200)))),
                max_depth=[None, 10, 15, 20, 30][int(rng.integers(0, 5))],
            ))
    return out


def etapa04b(cfg, modelos=("XGB", "RF"), blocos=(20,)):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    buf = buffer_km(cfg, G)
    k = int(cfg["particao"]["k_folds"])
    n_int = int(cfg["ajuste"]["folds_internos"])
    R = ["ETAPA 04b · AJUSTE ANINHADO DE HIPERPARÂMETROS (busca aleatória; fold externo nunca usado na escolha)",
         f"{cfg['ajuste']['n_configs']} configurações por modelo | treino interno {cfg['ajuste']['n_treino_interno']:,} células | "
         f"validação interna {cfg['ajuste']['n_validacao_interna']:,} células | {n_int} fold(s) interno(s) por fold externo | faixa {buf:.2f} km", ""]
    for b in blocos:
        _, fa = carregar_folds(cfg, b)
        dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz")["dist_amostra_km"]
        for nome in modelos:
            configs = sortear_configs(nome, int(cfg["ajuste"]["n_configs"]), rng_para(cfg, "configs", nome), cfg)
            escolhidos, linhas = {}, []
            t_ini = time.time()
            for f in range(k):
                outros = [g for g in range(k) if g != f]
                vs = [outros[(f + i) % len(outros)] for i in range(n_int)]
                notas = np.zeros((len(configs), len(vs)))
                iters = np.zeros((len(configs), len(vs)))
                for jv, v in enumerate(vs):
                    tr, va = treino_teste(fa, dist_am, v, buf, excluir=(f,))
                    rng = rng_para(cfg, "interno", int(b), f, v)
                    itr = subamostrar(tr, int(cfg["ajuste"]["n_treino_interno"]), rng)
                    iva = subamostrar(va, int(cfg["ajuste"]["n_validacao_interna"]), rng)
                    for jc, p in enumerate(configs):
                        ev = (X[iva], y[iva]) if nome == "XGB" else None
                        pr, info = ajustar_prever(nome + "_aj", cfg, X[itr], y[itr], X[iva], ncl, params=p, eval_set=ev)
                        notas[jc, jv] = f1m(y[iva], pr.argmax(1))
                        iters[jc, jv] = info.get("best_iteration", -1) + 1
                    log(f"   {nome} | {b} km | externo {f} | interno {v}: melhor F1 interno {notas[:, jv].max():.3f}")
                best = int(notas.mean(axis=1).argmax())
                p = dict(configs[best])
                if nome == "XGB":
                    p.pop("early_stopping_rounds")
                    p["n_estimators"] = int(max(50, round(iters[best].mean())))   # rodadas escolhidas na validação interna
                escolhidos[f] = p
                linhas += [dict(etapa="04b", modelo=nome, bloco_km=b, fold=f, metrica="f1_interno_melhor", valor=float(notas[best].mean())),
                           dict(etapa="04b", modelo=nome, bloco_km=b, fold=f, metrica="f1_interno_padrao_mediana_configs", valor=float(np.median(notas.mean(1)))),
                           dict(etapa="04b", modelo=nome, bloco_km=b, fold=f, metrica="params", valor="", obs=json.dumps(p))]
                R.append(f"{nome} | blocos {b} km | fold externo {f}: F1 interno da melhor = {notas[best].mean():.3f} "
                         f"(mediana das configs {np.median(notas.mean(1)):.3f}) | {json.dumps(p)}")
            registrar(cfg, linhas, etapa="04b", modelo=nome, bloco_km=b)
            log(f"busca {nome} {b} km: {time.time() - t_ini:.0f} s; retreinando no treino externo...")
            etapa04(cfg, [nome + "_aj"], [b], params_por_fold=escolhidos)
            R.append("")
    salvar_texto(cfg, f"04b_ajuste_{'_'.join(str(b) for b in blocos)}km.txt", R)
    log("\n".join(R))


# ── CNN: código de ajuste pronto, NÃO executado por padrão (modelos.CNN.ativa = false) ──
ESPACO_CNN = dict(lr=(1e-4, 3e-3), dropout=(0.1, 0.5), epocas_max=40, paciencia=5)


def sortear_configs_cnn(n, rng):
    return [dict(lr=float(10 ** rng.uniform(np.log10(ESPACO_CNN["lr"][0]), np.log10(ESPACO_CNN["lr"][1]))),
                 dropout=float(rng.uniform(*ESPACO_CNN["dropout"])),
                 epocas_max=ESPACO_CNN["epocas_max"], paciencia=ESPACO_CNN["paciencia"]) for _ in range(n)]
