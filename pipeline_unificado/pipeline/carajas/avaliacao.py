"""Etapa 05 · Avaliação: F1 macro, acurácia balanceada, F1 por classe, por fold (média ± desvio),
diferenças pareadas por fold, F1 longe dos contatos e F1 em células medidas × interpoladas."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from .atributos import carregar_amostras
from .modelos import arquivo_oof
from .util import log, registrar, salvar_texto


def ece(proba, y, bins=15):
    """Erro de calibração esperado (confiança = probabilidade da classe prevista)."""
    conf = proba.max(axis=1)
    acerto = (proba.argmax(axis=1) == y).astype(float)
    cortes = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(cortes[:-1], cortes[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - acerto[m].mean())
    return float(e)


def f1m(y, p):
    return float(f1_score(y, p, labels=np.unique(y), average="macro", zero_division=0))


def metricas_fold(y, proba, ncl):
    p = proba.argmax(axis=1)
    f1c = f1_score(y, p, labels=np.arange(ncl), average=None, zero_division=0)
    f1c = np.where(np.bincount(y, minlength=ncl) > 0, f1c, np.nan)
    return dict(f1_macro=f1m(y, p), acc_balanceada=float(balanced_accuracy_score(y, p)),
                acuracia=float((p == y).mean())), f1c


def avaliar(cfg, nome, b, A):
    arq = arquivo_oof(cfg, nome, b)
    if not arq.is_file():
        return None
    z = np.load(arq)
    proba, fold = z["proba"].astype(np.float32), z["fold"]
    y = A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    k = int(fold.max()) + 1
    dmin = float(cfg["avaliacao"]["distancia_contato_km"])
    out = dict(por_fold=[], f1c=[], longe=[], medidas=[], interp=[], ece=[], folds=[])
    for f in range(k):
        m = (fold == f) & np.isfinite(proba[:, 0])
        if not m.any():
            continue
        met, f1c = metricas_fold(y[m], proba[m], ncl)
        out["folds"].append(f)
        out["por_fold"].append(met)
        out["f1c"].append(f1c)
        lo = m & (A["dist_contato_km"] >= dmin)
        out["longe"].append(f1m(y[lo], proba[lo].argmax(1)) if lo.sum() > 100 else np.nan)
        for chave, sel in (("medidas", A["medido"]), ("interp", ~A["medido"])):
            s = m & sel
            out[chave].append(f1m(y[s], proba[s].argmax(1)) if s.sum() > 100 else np.nan)
        out["ece"].append(ece(proba[m], y[m], cfg["calibracao"]["ece_bins"]))
    out["f1c"] = np.array(out["f1c"])
    m = np.isfinite(proba[:, 0])
    out["f1_agregado"] = f1m(y[m], proba[m].argmax(1))
    out["cobertura"] = float(m.mean())
    return out


def ms(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")) if len(v) else (float("nan"), float("nan"))


def etapa05(cfg, modelos, blocos, referencia="XGB"):
    A = carregar_amostras(cfg)
    classes = cfg["dados"]["classes"]
    R = ["ETAPA 05 · AVALIAÇÃO (validação cruzada espacial, probabilidades fora do fold)",
         "F1 macro = média das classes presentes no fold de teste; média ± desvio-padrão entre os folds.", "",
         f"{'modelo':9s} {'bloco':>5s} {'F1 macro':>15s} {'acc. bal.':>15s} {'F1 >1km cont.':>15s} {'F1 agreg.':>9s} {'ECE':>13s}"]
    res = {}
    for b in blocos:
        for nome in modelos:
            r = avaliar(cfg, nome, b, A)
            if r is None:
                continue
            res[(nome, b)] = r
            f1 = [d["f1_macro"] for d in r["por_fold"]]
            ba = [d["acc_balanceada"] for d in r["por_fold"]]
            linhas = []
            for f, d in zip(r["folds"], r["por_fold"]):
                for met, v in d.items():
                    linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica=met, valor=v))
                linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica="f1_macro_longe_contatos", valor=r["longe"][f]))
                linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica="ece", valor=r["ece"][f]))
                linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica="f1_macro_medidas", valor=r["medidas"][f]))
                linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica="f1_macro_interpoladas", valor=r["interp"][f]))
                for c, v in zip(classes, r["f1c"][f]):
                    linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold=f, metrica="f1_classe", classe=c, valor=float(v)))
            if len(r["folds"]) < int(cfg["particao"]["k_folds"]):
                linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold="n_folds", metrica="folds_avaliados", valor=len(r["folds"]),
                                   obs="folds " + ",".join(map(str, r["folds"]))))
            for met, v in (("f1_macro", f1), ("acc_balanceada", ba), ("f1_macro_longe_contatos", r["longe"]), ("ece", r["ece"])):
                mu, sd = ms(v)
                linhas += [dict(etapa="05", modelo=nome, bloco_km=b, fold="media", metrica=met, valor=mu),
                           dict(etapa="05", modelo=nome, bloco_km=b, fold="desvio", metrica=met, valor=sd)]
            linhas.append(dict(etapa="05", modelo=nome, bloco_km=b, fold="agregado", metrica="f1_macro", valor=r["f1_agregado"]))
            registrar(cfg, linhas, etapa="05", modelo=nome, bloco_km=b)
            fm, fs = ms(f1)
            bm, bs = ms(ba)
            lm, ls_ = ms(r["longe"])
            em, es = ms(r["ece"])
            R.append(f"{nome:9s} {b:>5} {fm:7.3f} ± {fs:5.3f} {bm:7.3f} ± {bs:5.3f} {lm:7.3f} ± {ls_:5.3f} {r['f1_agregado']:9.3f} {em:5.3f} ± {es:5.3f}")
    # diferenças pareadas por fold contra a referência
    R += ["", f"DIFERENÇAS PAREADAS POR FOLD (F1 macro do modelo − {referencia}; mesmos folds e mesma amostra de treino)",
          f"{'modelo':9s} {'bloco':>5s} {'Δ médio':>8s} {'desvio':>7s} {'folds com Δ>0':>14s}   Δ por fold"]
    for (nome, b), r in res.items():
        if nome == referencia or (referencia, b) not in res:
            continue
        rr = res[(referencia, b)]
        comuns = [f for f in r["folds"] if f in rr["folds"]]
        if len(comuns) < 2:
            continue
        a = np.array([r["por_fold"][r["folds"].index(f)]["f1_macro"] for f in comuns])
        c = np.array([rr["por_fold"][rr["folds"].index(f)]["f1_macro"] for f in comuns])
        d = a - c
        registrar(cfg, [dict(etapa="05_pareado", modelo=nome, bloco_km=b, fold=f, metrica=f"delta_f1_vs_{referencia}", valor=float(v)) for f, v in zip(comuns, d)]
                  + [dict(etapa="05_pareado", modelo=nome, bloco_km=b, fold="media", metrica=f"delta_f1_vs_{referencia}", valor=float(d.mean()))],
                  etapa="05_pareado", modelo=nome, bloco_km=b)
        R.append(f"{nome:9s} {b:>5} {d.mean():+8.3f} {d.std(ddof=1):7.3f} {int((d > 0).sum()):>8d}/{len(d)}     " + " ".join(f"{v:+.3f}" for v in d))
    # por classe (média entre folds)
    for (nome, b), r in res.items():
        if nome != referencia:
            continue
        R += ["", f"F1 POR CLASSE · {nome} · blocos {b} km (média ± desvio entre folds; n folds com a classe)"]
        for j, c in enumerate(classes):
            mu, sd = ms(r["f1c"][:, j])
            R.append(f"   {c:20s} {mu:6.3f} ± {sd:5.3f} ({int(np.isfinite(r['f1c'][:, j]).sum())})")
    if not A["medido"].all():
        R += ["", "CÉLULAS MEDIDAS × INTERPOLADAS (F1 macro médio entre folds)"]
        for (nome, b), r in res.items():
            R.append(f"   {nome:9s} {b:>3} km: medidas {ms(r['medidas'])[0]:.3f} | interpoladas {ms(r['interp'])[0]:.3f}")
    salvar_texto(cfg, "05_avaliacao.txt", R)
    log("\n".join(R))
    return res
