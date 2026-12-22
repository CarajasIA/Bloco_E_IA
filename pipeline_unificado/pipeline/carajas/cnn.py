"""Etapa 04c · CNN 2D sobre janelas multicanal (patches centrados em cada célula) + conjunto CNN+XGBoost.

Canais: os 8 atributos da célula (Kperc, eU, eTh, MAGIGRF, log10 ASA, BOUG, GBOUG, BOUGRES), padronizados
(média e desvio da área inteira, sem rótulos), NaN -> 0, mais uma máscara de dado válido.
Em cada fold externo f da CV espacial, o fold seguinte (f+1 mod k) é a validação interna da parada antecipada
(F1 macro) e sai do treino, com a mesma faixa de exclusão. Pesos de classe balanceados na perda, sem aumento de
dados (girar ou espelhar janelas distorceria a magnetometria, que depende da direção do campo).

Versão reduzida (CPU) por padrão: ver modelos.CNN em config.yaml. Se a estimativa feita após o 1º fold passar
de `limite_horas`, só os 2 primeiros folds são rodados, e isso fica registrado no relatório.
A versão completa (janela 63, 100 mil células, 40 épocas) roda no Google Colab com GPU:
notebooks/colab_cnn_completa.ipynb."""
import time

import numpy as np

from .atributos import buffer_km, carregar_amostras, grades_celula
from .avaliacao import metricas_fold
from .dados import grade
from .modelos import arquivo_oof
from .particao import carregar_folds, treino_teste
from .util import log, registrar, rng_para, salvar_texto, subamostrar


def _rede(n_canais, ncl, dropout):
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(n_canais, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(dropout), nn.Linear(64, ncl))


class Janelas:
    """Extrai patches (n, C, p, p) de uma grade multicanal já com borda; a grade é preenchida uma única vez."""

    def __init__(self, canais, nx, patch):
        from numpy.lib.stride_tricks import sliding_window_view
        r = patch // 2
        self.pad = np.pad(canais, ((0, 0), (r, r), (r, r)))
        self.sw = sliding_window_view(self.pad, (patch, patch), axis=(1, 2))   # (C, ny, nx, p, p), sem cópia
        self.nx = nx

    def __call__(self, idx):
        j, i = np.divmod(idx, self.nx)
        return np.ascontiguousarray(self.sw[:, j, i].transpose(1, 0, 2, 3))


def montar_canais(cfg):
    gc = grades_celula(cfg)
    canais, valido = [], None
    for g in gc.values():
        ok = np.isfinite(g)
        valido = ok if valido is None else (valido & ok)
        mu, sd = np.nanmean(g), np.nanstd(g)
        canais.append(np.where(ok, (g - mu) / sd, 0).astype(np.float32))
    canais.append(valido.astype(np.float32))
    return np.stack(canais).astype(np.float32)


def treinar_cnn(jan, itr, ytr, iva, yva, ncl, lr, dropout, epocas_max, paciencia, semente, lote=256, n_canais=None):
    """Treina com parada antecipada na validação interna (F1 macro); devolve modelo, nº de épocas e F1 de validação."""
    import torch
    from sklearn.metrics import f1_score
    torch.manual_seed(semente)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _rede(n_canais, ncl, dropout).to(dev)
    peso = torch.tensor(len(ytr) / (ncl * np.maximum(np.bincount(ytr, minlength=ncl), 1)), dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    perda = torch.nn.CrossEntropyLoss(weight=peso)
    melhor, melhor_ep, estado, sem_melhora = -1, 0, None, 0
    for ep in range(epocas_max):
        t0 = time.time()
        net.train()
        ordem = np.random.default_rng(semente + ep).permutation(len(itr))
        for ini in range(0, len(ordem), lote):
            sel = ordem[ini:ini + lote]
            xb = torch.from_numpy(jan(itr[sel])).to(dev)
            yb = torch.from_numpy(ytr[sel]).to(dev)
            opt.zero_grad()
            perda(net(xb), yb).backward()
            opt.step()
        pv = prever_cnn(net, jan, iva, dev).argmax(1)
        nota = f1_score(yva, pv, labels=np.unique(yva), average="macro", zero_division=0)
        log(f"      CNN época {ep + 1}: F1 validação {nota:.3f} ({time.time() - t0:.0f} s)")
        if nota > melhor:
            melhor, melhor_ep, sem_melhora = nota, ep + 1, 0
            estado = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
    net.load_state_dict(estado)
    return net, melhor_ep, melhor


def prever_cnn(net, jan, idx, dev, lote=2048):
    import torch
    net.eval()
    out = []
    with torch.no_grad():
        for ini in range(0, len(idx), lote):
            xb = torch.from_numpy(jan(idx[ini:ini + lote])).to(dev)
            out.append(torch.softmax(net(xb), 1).cpu().numpy())
    return np.vstack(out)


def etapa04_cnn(cfg, bloco_km):
    import torch
    import os
    torch.set_num_threads(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4))
    G = grade(cfg)
    A = carregar_amostras(cfg)
    y = A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    c = cfg["modelos"]["CNN"]
    patch = int(c["patch"])
    canais = montar_canais(cfg)
    jan = Janelas(canais, G["nx"], patch)
    _, fa = carregar_folds(cfg, bloco_km)
    dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(bloco_km)}km.npz")["dist_amostra_km"]
    buf = max(buffer_km(cfg, G), patch * G["dx"] / 2000.0)
    k = int(cfg["particao"]["k_folds"])
    folds = list(c.get("folds") or range(k))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proba = np.full((len(y), ncl), np.nan, dtype=np.float32)
    info, reduzido = [], False
    t_ini = time.time()
    for n, f in enumerate(folds):
        v = (f + 1) % k
        tr, te = treino_teste(fa, dist_am, f, buf, excluir=(v,))
        va = np.flatnonzero(fa == v)
        rng = rng_para(cfg, "cnn", int(bloco_km), f)
        itr, iva = subamostrar(tr, int(c["n_treino"]), rng), subamostrar(va, int(c["n_validacao"]), rng)
        t0 = time.time()
        net, ep, nota = treinar_cnn(jan, A["idx"][itr], y[itr], A["idx"][iva], y[iva], ncl, c["lr"], c["dropout"],
                                    int(c["epocas_max"]), int(c["paciencia"]), int(cfg["semente"]), n_canais=canais.shape[0])
        t_treino = time.time() - t0
        proba[te] = prever_cnn(net, jan, A["idx"][te], dev)
        t_fold = time.time() - t0
        f1 = metricas_fold(y[te], proba[te], ncl)[0]["f1_macro"]
        info.append(dict(fold=f, epocas=ep, f1_val=nota, f1_teste=f1, t_treino=t_treino, t_fold=t_fold, n_treino=len(itr)))
        log(f"   CNN | {bloco_km} km | fold {f}: {ep} épocas (F1 val {nota:.3f}) | F1 teste {f1:.3f} | {t_fold / 60:.1f} min")
        if n == 0 and c.get("folds") is None:
            est = t_fold * len(folds) / 3600
            if est > float(c.get("limite_horas", 2.0)):
                folds_rest = folds[1:2]
                log(f"   estimativa para {len(folds)} folds = {est:.1f} h > {c.get('limite_horas', 2.0)} h: só os folds {[f] + folds_rest}")
                reduzido = True
                folds[:] = [f] + folds_rest
        if reduzido and n + 1 >= len(folds):
            break
    np.savez_compressed(arquivo_oof(cfg, "CNN", bloco_km), proba=proba.astype(np.float16), fold=fa,
                        info=np.array(repr(info)), patch=patch)
    # conjunto CNN + XGBoost (média simples das probabilidades, só onde a CNN previu)
    px = np.load(arquivo_oof(cfg, "XGB", bloco_km))["proba"].astype(np.float32)
    ok = np.isfinite(proba[:, 0])
    pc = np.full_like(proba, np.nan)
    pc[ok] = 0.5 * (proba[ok] + px[ok])
    np.savez_compressed(arquivo_oof(cfg, "CNN_XGB", bloco_km), proba=pc.astype(np.float16), fold=fa)
    R = [f"ETAPA 04c · CNN 2D ({'versão reduzida, CPU' if dev == 'cpu' else 'GPU'}; blocos {bloco_km} km)",
         f"Janela {patch}×{patch} células ({patch * G['dx'] / 1000:.1f} km) | {canais.shape[0]} canais | treino {int(c['n_treino']):,} células | "
         f"validação interna {int(c['n_validacao']):,} (fold seguinte) | até {c['epocas_max']} épocas, paciência {c['paciencia']} | "
         f"lr {c['lr']} | dropout {c['dropout']} | faixa {buf:.2f} km",
         f"Folds rodados: {[d['fold'] for d in info]}" + (" (REDUZIDO a 2 folds pela estimativa de tempo)" if reduzido else "")
         + f" | tempo total {(time.time() - t_ini) / 60:.0f} min", "",
         f"{'fold':>4s} {'épocas':>6s} {'F1 val':>7s} {'CNN':>7s} {'XGB':>7s} {'CNN+XGB':>8s} {'Δ CNN':>7s} {'Δ conj.':>8s}"]
    linhas = []
    for d in info:
        m = fa == d["fold"]
        fx = metricas_fold(y[m], px[m], ncl)[0]["f1_macro"]
        fc = metricas_fold(y[m], pc[m], ncl)[0]["f1_macro"]
        R.append(f"{d['fold']:>4d} {d['epocas']:>6d} {d['f1_val']:7.3f} {d['f1_teste']:7.3f} {fx:7.3f} {fc:8.3f} {d['f1_teste'] - fx:+7.3f} {fc - fx:+8.3f}")
        linhas += [dict(etapa="04c", modelo="CNN", bloco_km=bloco_km, fold=d["fold"], metrica="epocas", valor=d["epocas"]),
                   dict(etapa="04c", modelo="CNN", bloco_km=bloco_km, fold=d["fold"], metrica="minutos", valor=d["t_fold"] / 60),
                   dict(etapa="04c", modelo="CNN", bloco_km=bloco_km, fold=d["fold"], metrica="delta_f1_vs_XGB", valor=d["f1_teste"] - fx),
                   dict(etapa="04c", modelo="CNN_XGB", bloco_km=bloco_km, fold=d["fold"], metrica="delta_f1_vs_XGB", valor=fc - fx)]
    registrar(cfg, linhas, etapa="04c", bloco_km=bloco_km)
    R += ["", "Δ = F1 macro − F1 do XGBoost (etapa 04) no mesmo fold. A CNN usa só o valor dos 8 canais na janela; o XGBoost usa",
          "as 48 colunas (célula + média e desvio em janelas de 5 a 63 células). F1, acurácia balanceada e F1 por classe: etapa 05."]
    salvar_texto(cfg, f"04c_cnn_{int(bloco_km)}km.txt", R)
    log("\n".join(R))
