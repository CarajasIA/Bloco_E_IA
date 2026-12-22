"""Etapa 04 · Modelos: RF, XGBoost, regressão logística e duas linhas de base sem geofísica
(RF só com x, y; rótulo do vizinho mais próximo no treino). CNN: etapa 04c (carajas/cnn.py)."""
import time

import numpy as np

from .atributos import buffer_km, carregar_amostras
from .dados import grade
from .particao import carregar_folds, treino_teste
from .util import log, rng_para, subamostrar

MODELOS_GEOFISICA = ("RF", "XGB", "LOGIT", "RF_aj", "XGB_aj")
LINHAS_DE_BASE = ("RF_XY", "VIZINHO")


def criar(nome, cfg, params=None):
    p = dict(params or {})
    if nome in ("RF", "RF_XY", "RF_aj"):
        from sklearn.ensemble import RandomForestClassifier
        base = dict(cfg["modelos"]["RF"])
        base.update(p)
        base.setdefault("random_state", cfg["semente"])
        return RandomForestClassifier(n_jobs=-1, **base)
    if nome in ("XGB", "XGB_aj", "XGB_GEO_XY"):
        import xgboost
        base = dict(cfg["modelos"]["XGB"])
        base.update(p)
        base.setdefault("random_state", cfg["semente"])
        return xgboost.XGBClassifier(tree_method="hist", n_jobs=-1, objective="multi:softprob", **base)
    if nome == "LOGIT":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import RobustScaler
        return make_pipeline(RobustScaler(), LogisticRegression(class_weight="balanced", **cfg["modelos"]["LOGIT"]))
    raise ValueError(nome)


def ajustar_prever(nome, cfg, Xtr, ytr, Xte, ncl, params=None, eval_set=None):
    """Treina e devolve probabilidades (n_teste x ncl; zero nas classes ausentes do treino) e um dicionário de informações."""
    from sklearn.utils.class_weight import compute_sample_weight
    classes = np.unique(ytr)
    proba = np.zeros((len(Xte), ncl), dtype=np.float32)
    info = {}
    if nome == "VIZINHO":
        from scipy.spatial import cKDTree
        _, j = cKDTree(Xtr).query(Xte, k=1, workers=-1)
        proba[np.arange(len(Xte)), ytr[j]] = 1.0
        return proba, info
    if nome in ("XGB", "XGB_aj", "XGB_GEO_XY"):
        yc = np.searchsorted(classes, ytr)
        m = criar(nome, cfg, params)
        kw = dict(sample_weight=compute_sample_weight("balanced", yc))
        if eval_set is not None:
            Xv, yv = eval_set
            keep = np.isin(yv, classes)
            yvc = np.searchsorted(classes, yv[keep])
            kw.update(eval_set=[(Xv[keep], yvc)], sample_weight_eval_set=[compute_sample_weight("balanced", yvc)], verbose=False)
        m.fit(Xtr, yc, **kw)
        proba[:, classes] = m.predict_proba(Xte)
        if eval_set is not None:
            info["best_iteration"] = int(m.best_iteration)
        return proba, info
    m = criar(nome, cfg, params)
    m.fit(Xtr, ytr)
    cl = m.classes_ if hasattr(m, "classes_") else m[-1].classes_
    proba[:, cl] = m.predict_proba(Xte)
    return proba, info


def treinar(nome, cfg, Xtr, ytr, ncl, params=None):
    """Treina uma vez e devolve uma função prever(X) -> probabilidades (n x ncl)."""
    from sklearn.utils.class_weight import compute_sample_weight
    classes = np.unique(ytr)
    m = criar(nome, cfg, params)
    if nome in ("XGB", "XGB_aj", "XGB_GEO_XY"):
        yc = np.searchsorted(classes, ytr)
        m.fit(Xtr, yc, sample_weight=compute_sample_weight("balanced", yc))
        cl = classes
    else:
        m.fit(Xtr, ytr)
        cl = m.classes_
    def prever(X):
        p = np.zeros((len(X), ncl), dtype=np.float32)
        p[:, cl] = m.predict_proba(X)
        return p
    return prever


def entradas(nome, A, coords):
    """Matriz de entrada de cada modelo: geofísica (X) ou só coordenadas (linhas de base)."""
    if nome == "XGB_GEO_XY":                       # geofísica + coordenadas: a geofísica acrescenta algo à posição?
        return np.hstack([A["X"], coords.astype(np.float32)])
    return coords if nome in LINHAS_DE_BASE else A["X"]


def coordenadas(A, G):
    j, i = np.divmod(A["idx"], G["nx"])
    return np.column_stack([G["x"][i], G["y"][j]]).astype(np.float64)


def arquivo_oof(cfg, nome, bloco_km):
    return cfg["caminhos"]["cache"] / f"oof_{nome}_{int(bloco_km)}km.npz"


def amostra_treino(cfg, tr, bloco_km, f):
    """Amostra de treino determinística por (bloco, fold): a MESMA para todos os modelos (comparação pareada)."""
    return subamostrar(tr, cfg["modelos"]["n_treino"], rng_para(cfg, "treino", int(bloco_km), int(f)))


def etapa04(cfg, modelos, blocos, params_por_fold=None, sufixo=None):
    """Validação cruzada espacial: probabilidades fora do fold (OOF) de cada amostra, por modelo e tamanho de bloco."""
    G = grade(cfg)
    A = carregar_amostras(cfg)
    y = A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    coords = coordenadas(A, G)
    buf = buffer_km(cfg, G)
    k = int(cfg["particao"]["k_folds"])
    for b in blocos:
        _, fa = carregar_folds(cfg, b)
        dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz")["dist_amostra_km"]
        for nome in modelos:
            if nome == "CNN":
                if not cfg["modelos"]["CNN"]["ativa"]:
                    log("CNN desligada em config.yaml (modelos.CNN.ativa = false); pulando.")
                    continue
                from .cnn import etapa04_cnn
                etapa04_cnn(cfg, b)
                continue
            M = entradas(nome, A, coords)
            proba = np.full((len(y), ncl), np.nan, dtype=np.float32)
            tempos = []
            for f in range(k):
                tr, te = treino_teste(fa, dist_am, f, buf)
                if nome == "VIZINHO":
                    itr = tr                        # o vizinho mais próximo usa todas as células de treino
                else:
                    itr = amostra_treino(cfg, tr, b, f)
                ite = subamostrar(te, cfg["modelos"]["n_teste_max"], rng_para(cfg, "teste", int(b), int(f)))
                params = (params_por_fold or {}).get(f)
                t0 = time.time()
                proba[ite], _ = ajustar_prever(nome, cfg, M[itr], y[itr], M[ite], ncl, params=params)
                tempos.append(time.time() - t0)
                log(f"   {nome} | blocos {b} km | fold {f}: treino {len(itr):,} teste {len(ite):,} | {tempos[-1]:.0f} s")
            nome_arq = nome if sufixo is None else nome + sufixo
            np.savez_compressed(arquivo_oof(cfg, nome_arq, b), proba=proba.astype(np.float16), fold=fa, tempos=np.array(tempos),
                                params=np.array(repr(params_por_fold)))
            log(f"gravado {arquivo_oof(cfg, nome_arq, b).name}")
