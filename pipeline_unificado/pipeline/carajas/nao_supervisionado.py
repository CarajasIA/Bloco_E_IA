"""Etapa 08 · Não supervisionado: K-means e GMM (K = 7) nos MESMOS atributos do supervisionado;
ARI/NMI com a geologia, comparados a (i) um modelo nulo por deslocamento do mapa de agrupamentos
(50 deslocamentos de 20–60 km em direção aleatória, que preservam a forma e o tamanho dos domínios
mas destroem o alinhamento com a geologia) e (ii) o piso de posição (K-means só em x, y), como no E2."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .atributos import carregar_amostras
from .dados import grade
from .modelos import coordenadas
from .util import log, registrar, rng_para, salvar_texto, subamostrar


def deslocar(grid, dy, dx):
    out = np.full_like(grid, -1)
    ny, nx = grid.shape
    ys, yd = (slice(0, ny - dy), slice(dy, ny)) if dy >= 0 else (slice(-dy, ny), slice(0, ny + dy))
    xs, xd = (slice(0, nx - dx), slice(dx, nx)) if dx >= 0 else (slice(-dx, nx), slice(0, nx + dx))
    out[yd, xd] = grid[ys, xs]
    return out


def etapa08(cfg):
    G = grade(cfg)
    A = carregar_amostras(cfg)
    y = A["y"].astype(np.int64)
    K = int(cfg["nao_supervisionado"]["K"])
    rng = rng_para(cfg, "ns")
    Xs = StandardScaler().fit(A["X"][subamostrar(np.arange(len(y)), 200_000, rng)]).transform(A["X"]).astype(np.float32)
    ifit = subamostrar(np.arange(len(y)), int(cfg["nao_supervisionado"]["n_ajuste"]), rng)
    labs = {}
    log("K-means...")
    labs["KMEANS"] = KMeans(K, n_init=4, random_state=cfg["semente"]).fit(Xs[ifit]).predict(Xs)
    log("GMM...")
    labs["GMM"] = GaussianMixture(K, covariance_type="full", reg_covar=1e-1, n_init=2, random_state=cfg["semente"]).fit(Xs[ifit]).predict(Xs)
    xy = coordenadas(A, G)
    labs["POSICAO_XY"] = KMeans(K, n_init=4, random_state=cfg["semente"]).fit((xy - xy.mean(0))[ifit]).predict(xy - xy.mean(0))
    # alvo do modelo nulo: o mapa de rótulos COMPLETO (todas as células rotuladas), para que o mapa de
    # agrupamentos deslocado (definido nas células medidas, ao longo das linhas de voo) sempre tenha sobreposição grande
    rot = np.load(cfg["caminhos"]["cache"] / "base.npz")["rotulos"].astype(np.int16)
    n_sh = int(cfg["nao_supervisionado"]["n_deslocamentos"])
    dmin, dmax = cfg["nao_supervisionado"]["deslocamento_km"]
    rs = rng_para(cfg, "deslocamentos")
    ang = rs.uniform(0, 2 * np.pi, n_sh)
    dist = rs.uniform(dmin, dmax, n_sh) * 1000 / G["dx"]
    shifts = [(int(round(d * np.sin(a))), int(round(d * np.cos(a)))) for a, d in zip(ang, dist)]
    R = ["ETAPA 08 · NÃO SUPERVISIONADO (K = %d; atributos = os %d do supervisionado, padronizados)" % (K, A["X"].shape[1]),
         f"Modelo nulo: {n_sh} deslocamentos do mapa de agrupamentos de {dmin}–{dmax} km (direção aleatória); ARI/NMI na sobreposição.", "",
         f"{'método':11s} {'ARI':>6s} {'ARI nulo (média ± dp)':>23s} {'p':>6s} {'NMI':>6s} {'NMI nulo (média ± dp)':>23s} {'p':>6s}"]
    linhas = []
    for nome, lab in labs.items():
        ari, nmi = adjusted_rand_score(y, lab), normalized_mutual_info_score(y, lab)
        g = np.full(G["ny"] * G["nx"], -1, dtype=np.int16)
        g[A["idx"]] = lab
        g = g.reshape(G["ny"], G["nx"])
        na, nn = [], []
        for dy, dx in shifts:
            s = deslocar(g, dy, dx)
            m = (s >= 0) & (rot >= 0)
            if m.sum() < 0.3 * len(y):
                continue
            na.append(adjusted_rand_score(rot[m], s[m]))
            nn.append(normalized_mutual_info_score(rot[m], s[m]))
        na, nn = np.array(na), np.array(nn)
        linhas.append(dict(etapa="08", modelo=nome, metrica="n_deslocamentos_validos", valor=len(na)))
        pa = (1 + (na >= ari).sum()) / (1 + len(na))
        pn = (1 + (nn >= nmi).sum()) / (1 + len(nn))
        R.append(f"{nome:11s} {ari:6.3f} {na.mean():12.3f} ± {na.std():6.3f} {pa:6.3f} {nmi:6.3f} {nn.mean():12.3f} ± {nn.std():6.3f} {pn:6.3f}")
        linhas += [dict(etapa="08", modelo=nome, metrica="ARI", valor=float(ari)), dict(etapa="08", modelo=nome, metrica="NMI", valor=float(nmi)),
                   dict(etapa="08", modelo=nome, metrica="ARI_nulo_media", valor=float(na.mean())), dict(etapa="08", modelo=nome, metrica="ARI_nulo_dp", valor=float(na.std())),
                   dict(etapa="08", modelo=nome, metrica="NMI_nulo_media", valor=float(nn.mean())), dict(etapa="08", modelo=nome, metrica="NMI_nulo_dp", valor=float(nn.std())),
                   dict(etapa="08", modelo=nome, metrica="p_ARI", valor=float(pa)), dict(etapa="08", modelo=nome, metrica="p_NMI", valor=float(pn))]
        np.save(cfg["caminhos"]["cache"] / f"ns_{nome}.npy", lab.astype(np.int8))
    R += ["", "p = (1 + nº de deslocamentos com valor ≥ observado) / (1 + nº de deslocamentos). POSICAO_XY = piso de posição (sem geofísica)."]
    registrar(cfg, linhas, etapa="08")
    salvar_texto(cfg, "08_nao_supervisionado.txt", R)
    log("\n".join(R))
