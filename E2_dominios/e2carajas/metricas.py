# ──────────────────────────────────────────────────────────────────────
# metricas.py · COMO EU MEÇO SE UM MAPA DE DOMÍNIOS "ACHOU" A GEOLOGIA
# PROPÓSITO : ARI, V-measure, IoU, F1 dos contatos, silhueta e Davies-Bouldin de um mapa de domínios;
#             modelo nulo por deslocamento; estabilidade entre sementes; métricas por classe e por contato.
# FINALIDADE: A geologia entra AQUI e só aqui, como régua. Nenhum método vê o mapa geológico.
# AÇÃO      : Usado pelo notebook 03.
# ──────────────────────────────────────────────────────────────────────
import itertools

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score as ARI
from sklearn.metrics import (davies_bouldin_score, homogeneity_completeness_v_measure,
                             normalized_mutual_info_score, silhouette_score)

from . import config as cfg
from .dados import para_grade


def amostras_metricas(n):
    """Mesmo sorteio de sempre: 200 mil (não usada aqui) e depois 20 mil células para a silhueta e o DB
    (a silhueta em 970 mil células levaria horas; com 20 mil o valor já não muda na 2ª casa)."""
    rng = np.random.default_rng(cfg.SEMENTE_AMOSTRAS)
    rng.choice(n, cfg.N_AMOSTRA_AJUSTE, replace=False)
    return rng.choice(n, 20_000, replace=False)


def borda(g):
    """Marca as células onde o rótulo muda para a vizinha da direita ou de cima (só entre células válidas).
    Em células medidas, isso é a troca de domínio AO LONGO da linha de voo."""
    b = np.zeros(g.shape, bool)
    a = (np.diff(g, axis=0) != 0) & (g[:-1] >= 0) & (g[1:] >= 0)
    b[:-1] |= a
    a = (np.diff(g, axis=1) != 0) & (g[:, :-1] >= 0) & (g[:, 1:] >= 0)
    b[:, :-1] |= a
    return b


def f1_contatos(gd, gy, tol=cfg.TOLERANCIA_CONTATO_CEL):
    """F1 dos contatos (bF1): precisão = fração das bordas de domínio que caem a até 1 km de um contato
    geológico; revocação = fração dos contatos geológicos que têm uma borda de domínio a até 1 km."""
    bd, bg = borda(gd), borda(gy)
    P = (ndi.distance_transform_edt(~bg)[bd] <= tol).mean()
    R = (ndi.distance_transform_edt(~bd)[bg] <= tol).mean()
    return P, R, 2 * P * R / (P + R)


def avalia(lb, y, idx, ny, nx, X=None, s20=None):
    """Todas as métricas de um mapa de domínios (lb) contra a geologia (y), nas células medidas.
    ARI  : concordância par a par corrigida pelo acaso (0 = acaso, 1 = igual). É a métrica principal.
    V    : V-measure (média harmônica de homogeneidade e completude).
    IoU  : cada domínio casado com uma classe (algoritmo húngaro), média da interseção/união.
    bF1  : F1 dos contatos (tolerância de 1 km).
    sil, DB: qualidade interna do agrupamento (não usam a geologia)."""
    k = lb.max() + 1
    M = np.zeros((k, cfg.K))
    np.add.at(M, (lb, y), 1)
    nd, nc = M.sum(1), M.sum(0)
    IoU = M / (nd[:, None] + nc[None, :] - M)
    r, c = linear_sum_assignment(-IoU)
    maj = M.argmax(1)
    pm = maj[lb]
    iou_maj = np.mean([((pm == j) & (y == j)).sum() / max(((pm == j) | (y == j)).sum(), 1) for j in range(cfg.K)])
    h, cc, v = homogeneity_completeness_v_measure(y, lb)
    P, R, F = f1_contatos(para_grade(lb, idx, ny, nx), para_grade(y, idx, ny, nx))
    out = dict(K=int(k), ARI=ARI(y, lb), NMI=normalized_mutual_info_score(y, lb), homog=h, complet=cc, V=v,
               mIoU_maj=iou_maj, classes_cobertas=len(set(maj)), mIoU_hung=IoU[r, c].sum() / cfg.K,
               bF1=F, bP=P, bR=R, maior=nd.max() / nd.sum())
    if X is not None:
        out["sil"] = silhouette_score(X[s20], lb[s20])
        out["DB"] = davies_bouldin_score(X[s20], lb[s20])
    return out


DESLOCAMENTOS = [(a * cfg.DESLOCAMENTO_NULO_CEL, b * cfg.DESLOCAMENTO_NULO_CEL)
                 for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]


def ari_nulo(lb, y, idx, ny, nx):
    """Modelo nulo: desloco o mapa de domínios 20 km nas 8 direções e recalculo o ARI.
    O mapa deslocado tem os mesmos domínios, com a mesma forma e o mesmo tamanho, mas fora do lugar.
    O que sobra de ARI no deslocado vem só da 'textura' espacial (domínios grandes e contínuos), não da geologia.
    Ganho = ARI real − ARI do deslocado."""
    g = para_grade(lb, idx, ny, nx)
    v = []
    for o in DESLOCAMENTOS:
        s = np.roll(g, o, axis=(0, 1)).ravel()[idx]
        ok = s >= 0
        if ok.mean() >= 0.3:                          # só conta se ainda sobrepõe pelo menos 30% das células
            v.append(ARI(y[ok], s[ok]))
    return float(np.mean(v))


def estabilidade(rotulos):
    """ARI médio e mínimo entre todos os pares de sementes. 1 = o método dá sempre o mesmo mapa."""
    est = [ARI(rotulos[a], rotulos[b]) for a, b in itertools.combinations(rotulos, 2)]
    return float(np.mean(est)), float(np.min(est))


def rodada_central(rotulos):
    """A semente 'central' = a que mais concorda (ARI médio) com as outras. É o mapa que vai para as figuras,
    em vez de escolher a 'melhor' semente pelo ARI com a geologia (isso seria usar a geologia para escolher)."""
    sc = {a: np.mean([ARI(rotulos[a], rotulos[c]) for c in rotulos if c != a]) for a in rotulos}
    return max(sc, key=sc.get)


def ordena_por_tamanho(lb):
    """Renumera os domínios do maior (D1) para o menor."""
    ordem = np.argsort(-np.bincount(lb))
    nova = np.empty_like(ordem)
    nova[ordem] = np.arange(len(ordem))
    return nova[lb]


def ordena_dominios(lb, y):
    """Renumera os domínios só para APRESENTAR (é a numeração D1, D2, … dos slides): primeiro pela classe que
    domina o domínio, na ordem de config.CLASSES, e, entre domínios da mesma classe, do mais puro para o menos puro.
    Assim domínios parecidos ficam juntos nas tabelas. Não muda nenhuma métrica (o ARI não depende dos números)."""
    M = composicao(lb, y)
    ordem = sorted(range(len(M)), key=lambda i: (M[i].argmax(), -M[i].max()))
    nova = np.empty(len(M), int)
    nova[ordem] = np.arange(len(M))
    return nova[lb]


def composicao(lb, y):
    """% de cada classe dentro de cada domínio (linha = domínio)."""
    k = lb.max() + 1
    M = np.zeros((k, cfg.K))
    for i in range(k):
        s = y[lb == i]
        M[i] = np.bincount(s, minlength=cfg.K) / max(len(s), 1) * 100
    return M


def encaixe(lb, y, limiar=15):
    """Para cada célula: 2 = a classe dela é a dominante do seu domínio; 1 = é uma classe principal do domínio
    (≥ 15% dele); 0 = a classe dela quase não aparece no domínio ('fora')."""
    M = composicao(lb, y)
    dom = M.argmax(1)
    principal = M >= limiar
    return np.where(y == dom[lb], 2, np.where(principal[lb, y], 1, 0))


def por_classe(lb, y, idx, ny, nx):
    """Para cada classe: o domínio que mais se parece com ela (maior IoU), o IoU, o ARI binário
    (classe × esse domínio) e a pureza; mais os mesmos valores no mapa deslocado (nulo)."""
    def uma(lb_, y_):
        k = lb_.max() + 1
        M = np.zeros((k, cfg.K))
        np.add.at(M, (lb_, y_), 1)
        nd, nc = M.sum(1), M.sum(0)
        IoU = M / (nd[:, None] + nc[None, :] - M + 1e-9)
        out = []
        for c in range(cfg.K):
            d = int(IoU[:, c].argmax())
            out.append((d, IoU[d, c], ARI((y_ == c).astype(int), (lb_ == d).astype(int)), M[d, c] / max(nd[d], 1)))
        return out
    g = para_grade(lb, idx, ny, nx)
    real = uma(lb, y)
    nulos = []
    for o in DESLOCAMENTOS:
        s = np.roll(g, o, axis=(0, 1)).ravel()[idx]
        ok = s >= 0
        nulos.append(uma(s[ok].astype(np.int64), y[ok]))
    return [dict(classe=cfg.CLASSES[c], dominio=real[c][0] + 1, IoU=real[c][1], ARI_bin=real[c][2], pureza=real[c][3],
                 IoU_nulo=np.mean([n[c][1] for n in nulos]), ARI_nulo=np.mean([n[c][2] for n in nulos]))
            for c in range(cfg.K)]


def por_contato(lb, y, idx, ny, nx, tol=cfg.TOLERANCIA_CONTATO_CEL):
    """Para cada par de classes que se tocam: fração das células de contato que têm uma borda de domínio
    a até 1 km (revocação), no mapa real e na média dos 8 deslocados."""
    gy = para_grade(y, idx, ny, nx)
    pares = []
    for a, b, sh in [(gy[:, 1:], gy[:, :-1], (0, 1)), (gy[1:, :], gy[:-1, :], (1, 0))]:
        m = (a != b) & (a >= 0) & (b >= 0)
        pares.append((np.where(m), np.minimum(a, b)[m], np.maximum(a, b)[m], sh))
    g = para_grade(lb, idx, ny, nx)

    K2 = cfg.K * cfg.K

    def revoc(G):
        """acertos e total por par de classes (par codificado como a·9 + b)."""
        D = ndi.distance_transform_edt(~borda(G))
        hit, tot = np.zeros(K2), np.zeros(K2)
        for (r, c), lo, hi, sh in pares:
            par = lo.astype(int) * cfg.K + hi
            h = D[r + sh[0], c + sh[1]] <= tol
            hit += np.bincount(par, weights=h, minlength=K2)
            tot += np.bincount(par, minlength=K2)
        return hit, tot
    h, n = revoc(g)
    rn = np.mean([hh / np.maximum(nn, 1) for hh, nn in (revoc(np.roll(g, o, axis=(0, 1))) for o in DESLOCAMENTOS)], 0)
    return [dict(a=cfg.CLASSES[p // cfg.K], b=cfg.CLASSES[p % cfg.K], n=int(n[p]), rec=h[p] / n[p], rec_nulo=rn[p])
            for p in np.flatnonzero(n)]
