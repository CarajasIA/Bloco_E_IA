# ============================================================================
# NOTA (resultado do meu teste em 60 mil células, 7 features padronizadas):
#   eps ≤ 0.5  → 70–100 % de ruído e dezenas de microclusters
#   eps = 0.64 → ~49 % de ruído, ~27 clusters, maior cluster ~49 %  (padrão abaixo)
#   eps ≥ 0.77 → um cluster gigante (80–94 %) + pouco ruído
# Não há regime "equilibrado": dados geofísicos contínuos não têm vales de baixa
# densidade entre domínios. O "joelho" do k-distance (~1.3) dá eps grande demais.
# DBSCAN é útil aqui para achar NÚCLEOS densos/anomalias (ruído = transições
# ou valores raros), não para particionar a área toda como K-means/GMM.
# ============================================================================
# DBSCAN — continuação do notebook (usa: X, dv, FEATURES, idx_tr, idx_ev, lito,
# iy_v, ix_v, SHAPE, EXTENT, RS, S_MAG, mapa_cat, StandardScaler já criados)
# ============================================================================
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (silhouette_score, normalized_mutual_info_score, adjusted_rand_score)

# ---------------------------------------------------------------------------
# 1) Amostra de trabalho. DBSCAN é caro: 40–80 mil pontos é o teto prático.
# ---------------------------------------------------------------------------
N_DB = 60_000
rng_db = np.random.RandomState(RS)
idx_db = rng_db.choice(idx_tr, size=N_DB, replace=False)
X_db = X[idx_db]

# ---------------------------------------------------------------------------
# 2) Gráfico k-distance: ajuda a escolher eps (procure o "joelho" da curva)
#    regra de bolso: min_samples ≈ 2 × nº de features (7 → 14~20)
# ---------------------------------------------------------------------------
MIN_SAMPLES = 20
nn = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_db)
kdist = np.sort(nn.kneighbors(X_db)[0][:, -1])

# joelho = ponto de maior distância à reta que liga o início ao fim da curva
xs = np.arange(len(kdist)); p1, p2 = np.array([0, kdist[0]]), np.array([xs[-1], kdist[-1]])
v = (p2 - p1) / np.linalg.norm(p2 - p1)
dist = np.abs(v[0] * (kdist - p1[1]) - v[1] * (xs - p1[0]))   # distância à reta (produto vetorial 2D)
eps_joelho = kdist[dist.argmax()]

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(kdist); ax[0].axhline(eps_joelho, color='r', ls='--', label=f'joelho ≈ {eps_joelho:.2f}')
ax[0].set_title(f'k-distance (k = {MIN_SAMPLES})'); ax[0].set_xlabel('pontos ordenados'); ax[0].set_ylabel('distância ao k-ésimo vizinho'); ax[0].legend()
ax[1].plot(kdist); ax[1].set_ylim(0, np.percentile(kdist, 97)); ax[1].set_title('zoom (até o percentil 97)')
plt.tight_layout(); plt.show()
print(f'eps sugerido pelo joelho: {eps_joelho:.3f}  |  percentis 50/90/95 da k-dist: {np.percentile(kdist,[50,90,95]).round(2)}')

# ---------------------------------------------------------------------------
# 3) Varredura de (eps, min_samples). DBSCAN é MUITO sensível a esses dois.
# ---------------------------------------------------------------------------
y_db = lito[idx_db]
ok = y_db != 'OUTRAS'
linhas = []
for ms in (10, 20, 40):
    for eps in np.round(np.linspace(0.25, 0.9, 6), 2):
        lab = DBSCAN(eps=eps, min_samples=ms, n_jobs=-1).fit_predict(X_db)
        n_cl = len(set(lab)) - (1 if -1 in lab else 0)
        ruido = (lab == -1).mean() * 100
        maior = (np.bincount(lab[lab >= 0]).max() / len(lab) * 100) if n_cl else 0
        nmi = normalized_mutual_info_score(y_db[ok], lab[ok])
        linhas.append(dict(min_samples=ms, eps=eps, clusters=n_cl, ruido_pct=round(ruido, 1),
                           maior_cluster_pct=round(maior, 1), NMI_litologia=round(nmi, 3)))
grade = pd.DataFrame(linhas); display(grade)

# ---------------------------------------------------------------------------
# 4) Escolha final (EDITE depois de olhar a tabela acima)
#    Procure: nº de clusters > 1, ruído < ~15 %, maior cluster < ~80 %
# ---------------------------------------------------------------------------
EPS, MS = 0.64, 20   # melhor compromisso na minha grade de teste (ver nota no topo)
db = DBSCAN(eps=EPS, min_samples=MS, n_jobs=-1).fit(X_db)
lab_s = db.labels_
n_cl = len(set(lab_s)) - (1 if -1 in lab_s else 0)
print(f'DBSCAN(eps={EPS}, min_samples={MS}) → {n_cl} clusters | ruído = {(lab_s==-1).mean()*100:.1f} % | pontos-núcleo = {len(db.core_sample_indices_):,}')

# ---------------------------------------------------------------------------
# 5) Estender a TODAS as células (DBSCAN não tem predict):
#    célula recebe o rótulo do ponto-núcleo mais próximo se dist ≤ eps; senão, ruído (-1).
#    Isso reproduz a definição do DBSCAN (alcançável a partir de um núcleo).
# ---------------------------------------------------------------------------
nucleos = db.components_
lab_nucleos = lab_s[db.core_sample_indices_]
nn_core = NearestNeighbors(n_neighbors=1).fit(nucleos)
lab_db = np.empty(len(X), dtype='int16')
for i in range(0, len(X), 200_000):
    d_, j_ = nn_core.kneighbors(X[i:i+200_000])
    l = lab_nucleos[j_[:, 0]].astype('int16'); l[d_[:, 0] > EPS] = -1
    lab_db[i:i+200_000] = l
print(f'Todas as células: ruído = {(lab_db==-1).mean()*100:.1f} % | clusters = {len(np.unique(lab_db[lab_db>=0]))}')

# ---------------------------------------------------------------------------
# 6) Métricas (ruído NÃO conta como cluster) e assinatura física
# ---------------------------------------------------------------------------
ev = idx_ev[lab_db[idx_ev] >= 0]
print('NMI vs litologia (só células com cluster):', round(normalized_mutual_info_score(lito[ev], lab_db[ev]), 3))
print('NMI vs litologia (ruído = classe própria):', round(normalized_mutual_info_score(lito[idx_ev], lab_db[idx_ev]), 3))
amostra = rng_db.choice(ev, size=min(15_000, len(ev)), replace=False)
if len(np.unique(lab_db[amostra])) > 1:
    print('Silhouette (sem ruído):', round(silhouette_score(X[amostra], lab_db[amostra]), 3))
if 'lab_gm' in globals():
    print('ARI vs GMM (K=7):', round(adjusted_rand_score(lab_gm[idx_ev], lab_db[idx_ev]), 3))

tab = pd.DataFrame({'Cluster': lab_db, 'K (%)': 10**dv['logK'], 'eU (ppm)': 10**dv['logU'], 'eTh (ppm)': 10**dv['logTh'],
                    'mag (nT)': np.sinh(dv['mag_asinh']) * S_MAG, 'ASA': 10**dv['logASA'],
                    'Bouguer': dv['grav'], 'grav_res': dv['grav_res']})
res = tab.groupby('Cluster').median(); res['Área (%)'] = tab.groupby('Cluster').size() / len(tab) * 100
display(res.round(2))

# ---------------------------------------------------------------------------
# 7) Mapa (ruído em cinza) + tamanho dos clusters
# ---------------------------------------------------------------------------
ids = sorted(c for c in np.unique(lab_db) if c >= 0); k_ = max(len(ids), 1)
remap = {c: i for i, c in enumerate(ids)}
R = np.full(SHAPE, -2, dtype='int16'); R[iy_v, ix_v] = np.vectorize(lambda c: remap.get(c, -1))(lab_db)
fig, axes = plt.subplots(1, 2, figsize=(18, 8), gridspec_kw={'width_ratios': [1.4, 1]})
axes[0].imshow(np.ma.masked_where(R != -1, R), origin='lower', extent=EXTENT, cmap='Greys', vmin=-3, vmax=1, interpolation='nearest')
cm = plt.get_cmap('tab10' if k_ <= 10 else 'tab20', k_)
im = axes[0].imshow(np.ma.masked_less(R, 0), origin='lower', extent=EXTENT, cmap=cm, vmin=-0.5, vmax=k_-0.5, interpolation='nearest')
axes[0].set_title(f'DBSCAN (eps={EPS}, min_samples={MS}) — cinza = ruído', fontweight='bold')
axes[0].set_xlabel('UTM E (km)'); axes[0].set_ylabel('UTM N (km)'); plt.colorbar(im, ax=axes[0], ticks=range(k_), shrink=.7)
pct = res['Área (%)']; axes[1].bar([str(i) for i in pct.index], pct.values, color='#6C8EBF', edgecolor='k')
axes[1].set_title('% das células por cluster (-1 = ruído)'); axes[1].set_xlabel('Cluster'); axes[1].set_ylabel('%')
plt.tight_layout(); plt.show()
