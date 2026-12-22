"""Etapa 12 · Domínios do E2 como atributo extra do E1 (troca E2 → E1 prevista no enunciado, 11/11).

Em cada fold externo da CV espacial, um GMM com K componentes (o mesmo da etapa 08: covariância completa,
reg_covar 0,1, atributos padronizados) é ajustado SÓ nas células da amostra de treino daquele fold; as K
probabilidades de pertinência entram como colunas extras do XGBoost (modelo XGB_GMM). O GMM não vê rótulos,
mas também não vê o fold de teste: nada do teste entra no atributo.
A comparação com o XGBoost sem os domínios (etapa 04) é pareada: mesmos folds, mesma amostra de treino,
mesmos hiperparâmetros."""
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .atributos import buffer_km, carregar_amostras
from .avaliacao import f1m, metricas_fold
from .dados import grade
from .modelos import ajustar_prever, amostra_treino, arquivo_oof, coordenadas
from .particao import carregar_folds, treino_teste
from .util import log, registrar, salvar_texto


def probs_gmm(cfg, Xtr, Xs_list, K, semente):
    sc = StandardScaler().fit(Xtr)
    g = GaussianMixture(K, covariance_type="full", reg_covar=1e-1, n_init=2, random_state=semente).fit(sc.transform(Xtr))
    return [g.predict_proba(sc.transform(X)).astype(np.float32) for X in Xs_list]


def etapa12(cfg, blocos=(20, 60), com_xy=False):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    K = int(cfg["nao_supervisionado"]["K"])
    buf = buffer_km(cfg, G)
    k = int(cfg["particao"]["k_folds"])
    coords = coordenadas(A, G)
    R = [f"ETAPA 12 · DOMÍNIOS DO E2 (GMM K={K}, ajustado só no treino de cada fold) COMO ATRIBUTO EXTRA DO XGBOOST",
         "Comparação pareada por fold contra o XGBoost sem domínios (etapa 04): mesmos folds, mesma amostra de treino.", "",
         f"{'bloco':>5s} {'XGB':>15s} {'XGB + GMM':>15s} {'Δ médio':>8s} {'folds Δ>0':>9s}   Δ por fold"]
    variantes = [("XGB_GMM", False)] + ([("XGB_GEO_XY_GMM", True)] if com_xy else [])
    E2 = cfg["dominios_e2"].get("atributos_e2")     # 19/12: GMM do E2 final (X23 em asinh, K = 9, 5 inícios, todo o treino do fold)
    if E2:
        from .util import RAIZ
        X23 = np.load(RAIZ / E2)["X23"].astype(np.float32)
        assert len(X23) == len(y), "X23 do E2 não tem as mesmas células do E1"
        K = int(cfg["dominios_e2"].get("K", 9))
        R[0] = f"ETAPA 12 · DOMÍNIOS DO E2 (GMM K={K} nos 23 atributos do E2, ajustado só no treino de cada fold) COMO ATRIBUTO EXTRA DO XGBOOST"
    for b in blocos:
        _, fa = carregar_folds(cfg, b)
        dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz")["dist_amostra_km"]
        for nome, xy in variantes:
            proba = np.full((len(y), ncl), np.nan, dtype=np.float32)
            for f in range(k):
                tr, te = treino_teste(fa, dist_am, f, buf)
                itr = amostra_treino(cfg, tr, b, f)
                if E2:
                    g = GaussianMixture(K, covariance_type="full", reg_covar=0.1, init_params="k-means++", n_init=5, max_iter=500,
                                        random_state=f).fit(X23[tr])
                    ptr, pte = g.predict_proba(X23[itr]).astype(np.float32), g.predict_proba(X23[te]).astype(np.float32)
                else:
                    ptr, pte = probs_gmm(cfg, X[itr], [X[itr], X[te]], K, int(cfg["semente"]) + f)
                Mtr, Mte = np.hstack([X[itr], ptr]), np.hstack([X[te], pte])
                if xy:
                    Mtr, Mte = np.hstack([Mtr, coords[itr]]), np.hstack([Mte, coords[te]])
                proba[te], _ = ajustar_prever("XGB", cfg, Mtr, y[itr], Mte, ncl)
                log(f"   {nome} | {b} km | fold {f}: F1 {f1m(y[te], proba[te].argmax(1)):.3f}")
            np.savez_compressed(arquivo_oof(cfg, nome, b), proba=proba.astype(np.float16), fold=fa)
            ref = "XGB_GEO_XY" if xy else "XGB"
            zr = np.load(arquivo_oof(cfg, ref, b))
            pr = zr["proba"].astype(np.float32)
            a, c = [], []
            for f in range(k):
                m = fa == f
                a.append(metricas_fold(y[m], proba[m], ncl)[0]["f1_macro"])
                c.append(metricas_fold(y[m], pr[m], ncl)[0]["f1_macro"])
            a, c = np.array(a), np.array(c)
            d = a - c
            registrar(cfg, [dict(etapa="12", modelo=nome, bloco_km=b, fold=f, metrica=f"delta_f1_vs_{ref}", valor=float(v)) for f, v in enumerate(d)]
                      + [dict(etapa="12", modelo=nome, bloco_km=b, fold="media", metrica=f"delta_f1_vs_{ref}", valor=float(d.mean())),
                         dict(etapa="12", modelo=nome, bloco_km=b, fold="desvio", metrica=f"delta_f1_vs_{ref}", valor=float(d.std(ddof=1)))],
                      etapa="12", modelo=nome, bloco_km=b)
            R.append(f"{b:>5} {c.mean():7.3f} ± {c.std(ddof=1):5.3f} {a.mean():7.3f} ± {a.std(ddof=1):5.3f} {d.mean():+8.3f} {int((d > 0).sum()):>5d}/{k}   "
                     + " ".join(f"{v:+.3f}" for v in d) + ("" if not xy else "  (geofísica + x, y)"))
    R += ["", "Os mesmos números (F1, acurácia balanceada, F1 por classe) aparecem na etapa 05 como modelo XGB_GMM."]
    salvar_texto(cfg, "12_dominios_e2.txt", R)
    log("\n".join(R))
