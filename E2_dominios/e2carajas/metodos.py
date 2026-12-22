# ──────────────────────────────────────────────────────────────────────
# metodos.py · OS CINCO MÉTODOS NÃO SUPERVISIONADOS + O PISO DE POSIÇÃO
# PROPÓSITO : K-means, GMM, SOM, autoencoder (+ GMM no espaço latente) e UMAP (+ K-means no espaço do UMAP),
#             todos devolvendo um rótulo de domínio (0..K-1) por célula medida.
# FINALIDADE: Ter cada método numa função curta, com a configuração final do E2 e a semente explícita,
#             para que cada rodada possa ser refeita e dê o mesmo mapa.
# AÇÃO      : Quem chama é o scripts/rodar_dominios.py (ou o notebook 02). A geologia NÃO entra em
#             nenhuma destas funções: ela só é usada depois, como régua, no metricas.py.
# ──────────────────────────────────────────────────────────────────────
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from . import config as cfg


def amostras_fixas(n):
    """As duas amostras usadas por todos os métodos, sempre as mesmas:
    sub  = 200 mil células para ajustar o K-means;  metade = metade das células para o SOM e o autoencoder."""
    sub = np.random.default_rng(cfg.SEMENTE_AMOSTRAS).choice(n, cfg.N_AMOSTRA_AJUSTE, replace=False)
    metade = np.random.default_rng(11).choice(n, n // 2, replace=False)
    return sub, metade


def kmeans(X, semente, sub=None):
    """K-means com K = 9 e 10 inícios, ajustado em 50% das células (a mesma metade do SOM e do autoencoder);
    depois todas as células são classificadas. 'sub' fica só por compatibilidade, não é mais usado."""
    metade = np.random.default_rng(11).choice(len(X), len(X) // 2, replace=False)
    return KMeans(cfg.K, n_init=cfg.KMEANS_INICIOS, random_state=semente).fit(X[metade]).predict(X)


def gmm(X, semente):
    """GMM (mistura de gaussianas): cada domínio é uma 'nuvem' com forma e tamanho próprios (covariância cheia).
    Ajusta em TODAS as células. Devolve os rótulos e a log-verossimilhança média, que eu uso para escolher,
    entre 10 inícios, o melhor ajuste (o GMM é sensível ao ponto de partida)."""
    g = GaussianMixture(cfg.K, covariance_type="full", reg_covar=cfg.GMM_REG_COVAR, init_params="k-means++",
                        max_iter=500, random_state=semente).fit(X)
    return g.predict(X), float(g.score(X))


def som(X, semente, metade):
    """SOM (mapa auto-organizável) 5 × 5, treinado em lote, e depois os 25 neurônios cortados em K grupos
    por agrupamento hierárquico (ligação média). Cada célula recebe o grupo do neurônio mais parecido com ela."""
    r = np.random.default_rng(semente)
    Xs = X[metade]
    nx_, ny_ = cfg.SOM_GRADE
    W = Xs[r.choice(len(Xs), nx_ * ny_, replace=False)].astype(float)            # neurônios começam em células sorteadas
    P = np.array([(i, j) for i in range(nx_) for j in range(ny_)], float)
    D2 = ((P[:, None] - P[None]) ** 2).sum(-1)                                     # distância entre neurônios na grade 5×5
    s0, s1 = cfg.SOM_SIGMA
    for e in range(cfg.SOM_EPOCAS):
        s = s0 * (s1 / s0) ** (e / (cfg.SOM_EPOCAS - 1))                           # vizinhança encolhe a cada época
        H = np.exp(-D2 / (2 * s * s))
        bmu = NearestNeighbors(n_neighbors=1).fit(W).kneighbors(Xs, return_distance=False)[:, 0]
        acc = np.zeros((len(W), Xs.shape[1]))
        np.add.at(acc, bmu, Xs)
        n = np.bincount(bmu, minlength=len(W)).astype(float)
        W = (H @ acc) / np.maximum(H @ n, 1e-9)[:, None]                            # atualização em lote
    bmu = NearestNeighbors(n_neighbors=1).fit(W).kneighbors(X, return_distance=False)[:, 0]
    corte = fcluster(linkage(W, "average"), cfg.K, "maxclust") - 1
    return corte[bmu]


def autoencoder(X, semente, metade, sub):
    """Autoencoder 23 → 25 → 8 → 25 → 23 (tanh), treinado para reconstruir os atributos.
    O 'gargalo' de 8 dimensões resume os 23 atributos; o GMM agrupa nesse espaço de 8."""
    from sklearn.neural_network import MLPRegressor
    ae = MLPRegressor(hidden_layer_sizes=cfg.AE_CAMADAS, activation="tanh", alpha=1e-5, batch_size=1024,
                      early_stopping=True, n_iter_no_change=5, max_iter=cfg.AE_MAX_EPOCAS, random_state=semente).fit(X[metade], X[metade])
    h = np.tanh(np.tanh(X @ ae.coefs_[0] + ae.intercepts_[0]) @ ae.coefs_[1] + ae.intercepts_[1]).astype(np.float32)
    return GaussianMixture(cfg.K, covariance_type="full", reg_covar=1e-3, n_init=2, random_state=semente).fit(h[sub]).predict(h)


def umap_dominios(X48, semente):
    """UMAP em 9 dimensões numa amostra de 60 mil células, K-means (K = 6) no espaço do UMAP, e cada célula
    do mapa recebe o domínio que mais aparece entre as suas 24 vizinhas da amostra (voto, no espaço dos 48 atributos).
    Assim não é preciso projetar as 970 mil células no UMAP, o que estoura a memória do notebook."""
    import umap
    n = len(X48)
    s = np.random.default_rng(100 + semente).choice(n, cfg.UMAP_AMOSTRA, replace=False)
    emb = umap.UMAP(n_components=9, n_neighbors=cfg.UMAP_VIZINHOS, min_dist=0.0, random_state=semente).fit_transform(X48[s])
    viz = NearestNeighbors(n_neighbors=cfg.UMAP_KNN).fit(X48[s]).kneighbors(X48, return_distance=False)
    le = KMeans(cfg.K_UMAP, n_init=3, random_state=semente).fit_predict(emb)
    votos = np.zeros((n, cfg.K_UMAP), np.int16)
    for j in range(viz.shape[1]):
        np.add.at(votos, (np.arange(n), le[viz[:, j]]), 1)
    return votos.argmax(1)


def posicao(idx, ny, nx, semente=0):
    """Piso de posição: K-means só com as coordenadas (x, y) da célula, sem nenhuma geofísica.
    Diz quanto do ARI se consegue só cortando o mapa em K regiões compactas. Um método só 'acha geologia'
    se passar deste piso."""
    iy, ix = np.unravel_index(idx, (ny, nx))
    XY = np.c_[ix, iy].astype(np.float32)
    XY = (XY - XY.mean(0)) / XY.std(0)
    sub = np.random.default_rng(0).choice(len(XY), cfg.N_AMOSTRA_AJUSTE, replace=False)
    return KMeans(cfg.K, n_init=3, random_state=semente).fit(XY[sub]).predict(XY)


METODOS = {"km": "K-means", "gmm": "GMM", "som": "SOM", "umap": "UMAP", "ae": "Autoencoder"}
