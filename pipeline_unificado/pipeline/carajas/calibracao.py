"""Etapa 06 · Calibração: ECE antes e depois de calibração isotônica (um contra todos, renormalizada)
ajustada num fold INTERNO (nunca no fold de teste)."""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .atributos import buffer_km, carregar_amostras
from .avaliacao import ece, f1m
from .dados import grade
from .modelos import ajustar_prever
from .particao import carregar_folds, treino_teste
from .util import log, registrar, rng_para, salvar_texto, subamostrar


def isotonica(p_cal, y_cal, p):
    ncl = p.shape[1]
    out = np.zeros_like(p)
    for c in range(ncl):
        if (y_cal == c).sum() < 20:
            out[:, c] = p[:, c]
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal[:, c], (y_cal == c).astype(float))
        out[:, c] = iso.predict(p[:, c])
    s = out.sum(axis=1, keepdims=True)
    return np.where(s > 0, out / np.maximum(s, 1e-12), p)


def brier(p, y):
    t = np.zeros_like(p)
    t[np.arange(len(y)), y] = 1
    return float(((p - t) ** 2).sum(axis=1).mean())


def confiabilidade(p, y, bins=15):
    conf, ac = p.max(1), (p.argmax(1) == y)
    cortes = np.linspace(0, 1, bins + 1)
    rows = []
    for a, b in zip(cortes[:-1], cortes[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            rows.append((float(conf[m].mean()), float(ac[m].mean()), int(m.sum())))
    return rows


def etapa06(cfg, nome="XGB", blocos=(20,)):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    buf = buffer_km(cfg, G)
    k = int(cfg["particao"]["k_folds"])
    nb = int(cfg["calibracao"]["ece_bins"])
    R = [f"ETAPA 06 · CALIBRAÇÃO ({nome}; isotônica um-contra-todos ajustada num fold interno)", ""]
    for b in blocos:
        _, fa = carregar_folds(cfg, b)
        dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz")["dist_amostra_km"]
        linhas, P0, P1, YY = [], [], [], []
        for f in range(k):
            c = (f + 1) % k                                  # fold interno de calibração
            tr, te = treino_teste(fa, dist_am, f, buf, excluir=(c,))
            cal = np.flatnonzero(fa == c)
            rng = rng_para(cfg, "calib", int(b), f)
            itr = subamostrar(tr, cfg["modelos"]["n_treino"], rng)
            ical = subamostrar(cal, 100_000, rng)
            pr = ajustar_prever(nome, cfg, X[itr], y[itr], np.vstack([X[ical], X[te]]), ncl)[0]
            pc, pt = pr[:len(ical)], pr[len(ical):]
            pt_cal = isotonica(pc, y[ical], pt)
            e0, e1 = ece(pt, y[te], nb), ece(pt_cal, y[te], nb)
            b0, b1 = brier(pt, y[te]), brier(pt_cal, y[te])
            f0, f1 = f1m(y[te], pt.argmax(1)), f1m(y[te], pt_cal.argmax(1))
            P0.append(pt); P1.append(pt_cal); YY.append(y[te])
            R.append(f"blocos {b} km | fold {f} (calibração no fold {c}): ECE {e0:.3f} → {e1:.3f} | Brier {b0:.3f} → {b1:.3f} | F1 macro {f0:.3f} → {f1:.3f}")
            for met, v0, v1 in (("ece", e0, e1), ("brier", b0, b1), ("f1_macro", f0, f1)):
                linhas += [dict(etapa="06", modelo=nome, bloco_km=b, fold=f, metrica=f"{met}_antes", valor=v0),
                           dict(etapa="06", modelo=nome, bloco_km=b, fold=f, metrica=f"{met}_depois", valor=v1)]
        for met in ("ece_antes", "ece_depois", "brier_antes", "brier_depois", "f1_macro_antes", "f1_macro_depois"):
            v = np.array([l["valor"] for l in linhas if l["metrica"] == met])
            linhas += [dict(etapa="06", modelo=nome, bloco_km=b, fold="media", metrica=met, valor=float(v.mean())),
                       dict(etapa="06", modelo=nome, bloco_km=b, fold="desvio", metrica=met, valor=float(v.std(ddof=1)))]
            R.append(f"   {met:16s} {v.mean():.3f} ± {v.std(ddof=1):.3f}")
        registrar(cfg, linhas, etapa="06", modelo=nome, bloco_km=b)
        P0, P1, YY = np.vstack(P0), np.vstack(P1), np.concatenate(YY)
        np.savez_compressed(cfg["caminhos"]["cache"] / f"calibracao_{nome}_{int(b)}km.npz",
                            antes=np.array(confiabilidade(P0, YY, nb)), depois=np.array(confiabilidade(P1, YY, nb)))
        R.append("")
    salvar_texto(cfg, "06_calibracao.txt", R)
    log("\n".join(R))
