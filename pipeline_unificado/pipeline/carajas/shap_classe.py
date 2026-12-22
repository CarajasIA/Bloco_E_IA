"""Etapa 11 · SHAP por classe no XGBoost com geofísica (TreeSHAP exato via pred_contribs do XGBoost).

Em cada fold da CV espacial (blocos de `bloco_km`), o XGBoost é treinado na MESMA amostra da etapa 04 e explicado
em até `n_explicar` células do fold de teste (nunca vistas). Para cada classe c:
  - importância = média de |SHAP_c| nas células cuja classe verdadeira é c, somada por atributo
    (valor da célula + média e desvio nas 4 janelas) e por escala (célula, 5, 17, 31, 63 células);
  - sentido = correlação de Spearman entre o valor do atributo na célula e o SHAP_c total do atributo,
    em todas as células explicadas (> 0: valor alto empurra para a classe c).
Valores somados nos 5 folds (média)."""
import re

import numpy as np
from scipy.stats import spearmanr

from .atributos import buffer_km, carregar_amostras
from .dados import grade
from .modelos import amostra_treino, criar
from .particao import carregar_folds, treino_teste
from .util import log, registrar, rng_para, salvar_texto, subamostrar

GRUPO_FONTE = {"Kperc": "gamma", "eU": "gamma", "eTh": "gamma", "MAGIGRF": "magnetic", "ASA": "magnetic",
               "BOUG": "gravity", "GBOUG": "gravity", "BOUGRES": "gravity"}


def grupos_colunas(nomes):
    """Atributo e escala de cada coluna (ex.: 'Kperc_media17' -> ('Kperc', '17'); 'log10(ASA)' -> ('ASA', 'célula'))."""
    at, esc = [], []
    for n in nomes:
        m = re.match(r"^(?:log10\()?([A-Za-z]+)\)?(?:_(?:media|desvio)(\d+))?$", n)
        at.append(m.group(1))
        esc.append(m.group(2) or "célula")
    return np.array(at), np.array(esc)


def etapa11(cfg, bloco_km=20, n_explicar=20_000):
    import xgboost
    from sklearn.utils.class_weight import compute_sample_weight
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    nomes = [str(n) for n in A["nomes"]]
    classes = cfg["dados"]["classes"]
    ncl = len(classes)
    at, esc = grupos_colunas(nomes)
    atributos = list(dict.fromkeys(at))
    escalas = ["célula"] + [str(j) for j in cfg["atributos"]["janelas"]]
    buf = buffer_km(cfg, G)
    _, fa = carregar_folds(cfg, bloco_km)
    dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(bloco_km)}km.npz")["dist_amostra_km"]
    k = int(cfg["particao"]["k_folds"])
    imp_col = np.zeros((k, ncl, len(nomes)))         # média |SHAP_c| nas células da classe c
    n_cl = np.zeros((k, ncl))
    todos_sh, todos_x = [], []
    for f in range(k):
        tr, te = treino_teste(fa, dist_am, f, buf)
        itr = amostra_treino(cfg, tr, bloco_km, f)
        ite = subamostrar(te, n_explicar, rng_para(cfg, "shap", int(bloco_km), f))
        cl = np.unique(y[itr])
        yc = np.searchsorted(cl, y[itr])
        m = criar("XGB", cfg)
        m.fit(X[itr], yc, sample_weight=compute_sample_weight("balanced", yc))
        sh = m.get_booster().predict(xgboost.DMatrix(X[ite]), pred_contribs=True)   # (n, n_classes_treino, n_col + 1)
        full = np.zeros((len(ite), ncl, len(nomes)), dtype=np.float32)
        full[:, cl, :] = sh[:, :, :-1]
        for c in range(ncl):
            s = y[ite] == c
            n_cl[f, c] = s.sum()
            if s.any():
                imp_col[f, c] = np.abs(full[s, c, :]).mean(0)
        todos_sh.append(full)
        todos_x.append(X[ite])
        log(f"   SHAP | {bloco_km} km | fold {f}: {len(ite):,} células explicadas")
    sh = np.concatenate(todos_sh)
    Xe = np.concatenate(todos_x)
    imp = np.nanmean(np.where(n_cl[:, :, None] > 0, imp_col, np.nan), axis=0)       # (ncl, ncol)
    imp_at = np.stack([imp[:, at == a].sum(1) for a in atributos], 1)                 # (ncl, n_at)
    imp_esc = np.stack([imp[:, esc == e].sum(1) for e in escalas], 1)                 # (ncl, n_esc)
    # sentido: Spearman entre o valor do atributo na célula e o SHAP_c total do atributo
    sentido = np.zeros((ncl, len(atributos)))
    for j, a in enumerate(atributos):
        col = [i for i, n in enumerate(nomes) if at[i] == a and esc[i] == "célula"][0]
        tot = sh[:, :, at == a].sum(2)
        for c in range(ncl):
            sentido[c, j] = spearmanr(Xe[:, col], tot[:, c]).statistic
    np.savez_compressed(cfg["caminhos"]["cache"] / f"shap_XGB_{int(bloco_km)}km.npz", imp=imp, imp_at=imp_at, imp_esc=imp_esc,
                        sentido=sentido, atributos=np.array(atributos), escalas=np.array(escalas), nomes=np.array(nomes))
    linhas = []
    for c, cn in enumerate(classes):
        for j, a in enumerate(atributos):
            linhas += [dict(etapa="11", modelo="XGB", bloco_km=bloco_km, metrica=f"shap_abs_{a}", classe=cn, valor=float(imp_at[c, j])),
                       dict(etapa="11", modelo="XGB", bloco_km=bloco_km, metrica=f"shap_sentido_{a}", classe=cn, valor=float(sentido[c, j]))]
        for j, e in enumerate(escalas):
            linhas.append(dict(etapa="11", modelo="XGB", bloco_km=bloco_km, metrica=f"shap_abs_escala_{e}", classe=cn, valor=float(imp_esc[c, j])))
    registrar(cfg, linhas, etapa="11", modelo="XGB", bloco_km=bloco_km)

    frac_at = imp_at / imp_at.sum(1, keepdims=True)
    frac_esc = imp_esc / imp_esc.sum(1, keepdims=True)
    R = [f"ETAPA 11 · SHAP POR CLASSE (XGBoost com geofísica, CV espacial de {bloco_km} km; TreeSHAP exato, pred_contribs)",
         f"{k} folds × até {n_explicar:,} células de TESTE explicadas por fold; importância = média de |SHAP_c| nas células da classe c.",
         "Valores em % da soma da classe. Sentido (entre parênteses) = Spearman entre o valor na célula e o SHAP_c do atributo.", "",
         "1. POR ATRIBUTO (célula + média e desvio nas 4 janelas)",
         f"{'classe':20s} " + " ".join(f"{a:>14s}" for a in atributos)]
    for c, cn in enumerate(classes):
        R.append(f"{cn:20s} " + " ".join(f"{100 * frac_at[c, j]:5.1f}% ({sentido[c, j]:+.2f})" for j in range(len(atributos))))
    R += ["", "2. POR ESCALA (todas as variáveis daquela escala; a 'célula' inclui os 3 canais de gravimetria, que não têm janela)",
          f"{'classe':20s} " + " ".join(f"{e:>8s}" for e in escalas)]
    for c, cn in enumerate(classes):
        R.append(f"{cn:20s} " + " ".join(f"{100 * frac_esc[c, j]:7.1f}%" for j in range(len(escalas))))
    R += ["", "3. POR FONTE (gama: K, eU, eTh; magnetometria: MAGIGRF, ASA; gravimetria: BOUG, GBOUG, BOUGRES)"]
    for c, cn in enumerate(classes):
        fontes = {}
        for j, a in enumerate(atributos):
            fontes[GRUPO_FONTE.get(a, a)] = fontes.get(GRUPO_FONTE.get(a, a), 0) + frac_at[c, j]
        R.append(f"{cn:20s} " + " | ".join(f"{g} {100 * v:4.1f}%" for g, v in fontes.items()))
    R += ["", "4. ATRIBUTO DOMINANTE POR CLASSE (sentido: + = valor alto favorece a classe; − = valor baixo favorece)"]
    for c, cn in enumerate(classes):
        o = np.argsort(-frac_at[c])[:3]
        R.append(f"{cn:20s} " + "; ".join(f"{atributos[j]} {100 * frac_at[c, j]:.0f}% ({'+' if sentido[c, j] > 0 else '−'})" for j in o))
    salvar_texto(cfg, "11_shap.txt", R)
    log("\n".join(R))
