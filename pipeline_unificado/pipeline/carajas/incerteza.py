"""Etapa 13 · Incerteza: ensemble de sementes do XGBoost e entropia contra o erro perto dos contatos.

Cada membro m (m = 0..n-1) do ensemble usa outra semente no XGBoost (subsample e colsample) E outra amostra
de treino de n_treino células, sorteada no mesmo conjunto de treino do fold (CV espacial de `bloco_km`).
Por célula de teste:
  - p_ens  = média das probabilidades dos membros (modelo XGB_ENS na etapa 05);
  - desvio = desvio-padrão entre membros da probabilidade da classe prevista pelo ensemble (incerteza epistêmica);
  - voto   = fração dos membros que discordam da classe do ensemble;
  - H      = entropia normalizada de p_ens (incerteza total).
Relaciona H e o desvio com o erro (AUROC: quão bem a incerteza separa acertos de erros) e com a distância ao contato."""
import numpy as np
from sklearn.metrics import roc_auc_score

from .atributos import buffer_km, carregar_amostras
from .avaliacao import f1m
from .dados import grade
from .modelos import ajustar_prever, arquivo_oof
from .particao import carregar_folds, treino_teste
from .util import log, registrar, rng_para, salvar_texto, subamostrar

FAIXAS_KM = [0, 0.25, 0.5, 1, 2, 4, np.inf]


def entropia(p):
    pp = np.clip(p, 1e-9, 1)
    return -(pp * np.log(pp)).sum(1) / np.log(p.shape[1])


def etapa13(cfg, bloco_km=20, n_membros=5):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    buf = buffer_km(cfg, G)
    _, fa = carregar_folds(cfg, bloco_km)
    dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(bloco_km)}km.npz")["dist_amostra_km"]
    k = int(cfg["particao"]["k_folds"])
    membros = np.full((n_membros, len(y), ncl), np.nan, dtype=np.float16)
    for f in range(k):
        tr, te = treino_teste(fa, dist_am, f, buf)
        for s in range(n_membros):
            itr = subamostrar(tr, cfg["modelos"]["n_treino"], rng_para(cfg, "ensemble", int(bloco_km), f, s))
            p, _ = ajustar_prever("XGB", cfg, X[itr], y[itr], X[te], ncl, params=dict(random_state=int(cfg["semente"]) + 1000 * (s + 1)))
            membros[s, te] = p.astype(np.float16)
            log(f"   ensemble | {bloco_km} km | fold {f} | membro {s}: F1 {f1m(y[te], p.argmax(1)):.3f}")
    P = membros.astype(np.float32)
    ok = np.isfinite(P[0, :, 0])
    pe = np.full((len(y), ncl), np.nan, dtype=np.float32)
    pe[ok] = P[:, ok].mean(0)
    np.savez_compressed(arquivo_oof(cfg, "XGB_ENS", bloco_km), proba=pe.astype(np.float16), fold=fa)
    pred = pe[ok].argmax(1)
    desvio = P[:, ok][:, np.arange(ok.sum()), pred].std(0)
    voto = (P[:, ok].argmax(2) != pred[None]).mean(0)
    H = entropia(pe[ok])
    erro = (pred != y[ok])
    dist = A["dist_contato_km"][ok]
    np.savez_compressed(cfg["caminhos"]["cache"] / f"incerteza_XGB_ENS_{int(bloco_km)}km.npz", idx=A["idx"][ok], pred=pred.astype(np.int8),
                        erro=erro, H=H.astype(np.float16), desvio=desvio.astype(np.float16), voto=voto.astype(np.float16), dist=dist.astype(np.float16))

    f1_membros = [[f1m(y[(fa == f) & ok], P[s, (fa == f) & ok].argmax(1)) for f in range(k)] for s in range(n_membros)]
    f1_ens = [f1m(y[(fa == f) & ok], pe[(fa == f) & ok].argmax(1)) for f in range(k)]
    fm = np.array(f1_membros)
    auc_H, auc_d, auc_v = roc_auc_score(erro, H), roc_auc_score(erro, desvio), roc_auc_score(erro, voto)
    rho = np.corrcoef(H, desvio)[0, 1]
    R = [f"ETAPA 13 · INCERTEZA: ENSEMBLE DE {n_membros} SEMENTES DO XGBOOST (CV espacial, blocos de {bloco_km} km)",
         "Cada membro: outra semente do XGBoost e outra amostra de treino de "
         f"{cfg['modelos']['n_treino']:,} células no mesmo conjunto de treino do fold.", "",
         f"F1 macro dos membros (média dos folds): " + ", ".join(f"{v:.3f}" for v in fm.mean(1))
         + f" | ensemble {np.mean(f1_ens):.3f} ± {np.std(f1_ens, ddof=1):.3f}",
         f"Desvio entre membros (prob. da classe prevista): mediana {np.median(desvio):.3f}, p90 {np.percentile(desvio, 90):.3f} | "
         f"células em que algum membro discorda do ensemble: {100 * (voto > 0).mean():.1f}%",
         f"Correlação entropia × desvio entre membros: {rho:.2f}", "",
         "QUÃO BEM A INCERTEZA SEPARA ERROS DE ACERTOS (AUROC; 0,5 = nada, 1 = perfeito)",
         f"   entropia do ensemble {auc_H:.3f} | desvio entre membros {auc_d:.3f} | discordância de voto {auc_v:.3f}", "",
         "TAXA DE ERRO POR DECIL DE ENTROPIA",
         f"{'decil':>5s} {'H de':>6s} {'H até':>6s} {'erro':>6s} {'desvio méd.':>11s}"]
    linhas = [dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, metrica="auroc_erro_entropia", valor=float(auc_H)),
              dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, metrica="auroc_erro_desvio_membros", valor=float(auc_d)),
              dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, metrica="auroc_erro_voto", valor=float(auc_v)),
              dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, metrica="corr_entropia_desvio", valor=float(rho)),
              dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, metrica="desvio_membros_mediana", valor=float(np.median(desvio)))]
    for s in range(n_membros):
        linhas.append(dict(etapa="13", modelo=f"XGB_membro{s}", bloco_km=bloco_km, fold="media", metrica="f1_macro", valor=float(fm[s].mean())))
    q = np.quantile(H, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(q, H, side="right") - 1, 0, 9)
    curva = []
    for d in range(10):
        m = dec == d
        curva.append((float(H[m].mean()), float(erro[m].mean()), float(desvio[m].mean())))
        R.append(f"{d + 1:>5d} {q[d]:6.3f} {q[d + 1]:6.3f} {erro[m].mean():6.3f} {desvio[m].mean():11.3f}")
        linhas.append(dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, fold=f"decil{d + 1}", metrica="erro_por_decil_entropia", valor=float(erro[m].mean())))
    R += ["", "ENTROPIA, DESVIO E ERRO POR DISTÂNCIA AO CONTATO GEOLÓGICO (mapa 1:1M)",
          f"{'faixa (km)':>12s} {'células':>9s} {'erro':>6s} {'H média':>8s} {'desvio':>7s} {'AUROC H':>8s}"]
    por_dist = []
    for a, b in zip(FAIXAS_KM[:-1], FAIXAS_KM[1:]):
        m = (dist >= a) & (dist < b)
        au = roc_auc_score(erro[m], H[m]) if 0 < erro[m].mean() < 1 else np.nan
        por_dist.append((a, b, int(m.sum()), float(erro[m].mean()), float(H[m].mean()), float(desvio[m].mean()), float(au)))
        R.append(f"{a:>5g} – {b:<5g} {m.sum():>9,} {erro[m].mean():6.3f} {H[m].mean():8.3f} {desvio[m].mean():7.3f} {au:8.3f}")
        rot = f"{a:g}-{b:g}km"
        linhas += [dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, fold=rot, metrica="erro_por_distancia", valor=float(erro[m].mean())),
                   dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, fold=rot, metrica="entropia_por_distancia", valor=float(H[m].mean())),
                   dict(etapa="13", modelo="XGB_ENS", bloco_km=bloco_km, fold=rot, metrica="desvio_por_distancia", valor=float(desvio[m].mean()))]
    np.savez_compressed(cfg["caminhos"]["cache"] / f"incerteza_curvas_{int(bloco_km)}km.npz", curva=np.array(curva), por_dist=np.array(por_dist))
    R += ["", "Leitura: a entropia sobe perto dos contatos, onde o erro também sobe; parte desse erro é a generalização do mapa 1:1M",
          "(contatos traçados com precisão de quilômetros), não erro da geofísica. O desvio entre membros mede só a incerteza",
          "do modelo (epistêmica), que é pequena quando os membros veem dados parecidos; a entropia inclui a sobreposição das classes."]
    registrar(cfg, linhas, etapa="13", bloco_km=bloco_km)
    salvar_texto(cfg, "13_incerteza.txt", R)
    log("\n".join(R))
