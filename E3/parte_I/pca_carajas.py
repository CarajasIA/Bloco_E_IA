# ============================================================================
# PCA — continuação do notebook (usa: X, dv, FEATURES, idx_tr, idx_ev, lito,
# iy_v, ix_v, SHAPE, EXTENT, RS; opcionais: K_FINAL, lab_gm)
# X já está padronizado (média 0, desvio 1) → PCA sobre a matriz de CORRELAÇÃO,
# que é o correto aqui porque as features têm unidades e escalas diferentes.
# ============================================================================
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

K_PC = globals().get('K_FINAL', 7)
rng_pc = np.random.RandomState(RS)

# ---------------------------------------------------------------------------
# 1) Ajuste do PCA (só no TREINO, 200 mil células) e variância explicada
# ---------------------------------------------------------------------------
idx_pc = rng_pc.choice(idx_tr, size=min(200_000, len(idx_tr)), replace=False)
pca = PCA(n_components=len(FEATURES), random_state=RS).fit(X[idx_pc])
var = pca.explained_variance_ratio_; cum = np.cumsum(var)
nomes_pc = [f'PC{i+1}' for i in range(len(FEATURES))]

N_PC = int(np.searchsorted(cum, 0.90) + 1)          # nº de PCs p/ ≥ 90 % da variância
n_kaiser = int((pca.explained_variance_ > 1).sum())  # critério de Kaiser (autovalor > 1)
print(pd.DataFrame({'autovalor': pca.explained_variance_, 'var. (%)': var*100, 'acumulada (%)': cum*100}, index=nomes_pc).round(2))
print(f'\nPCs para ≥ 90 % da variância: {N_PC}  |  critério de Kaiser (autovalor > 1): {n_kaiser}')

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(nomes_pc, var*100, color='#6C8EBF', edgecolor='k'); ax[0].set_title('Scree plot'); ax[0].set_ylabel('% da variância')
ax2 = ax[0].twinx(); ax2.plot(nomes_pc, pca.explained_variance_, 'ko--'); ax2.axhline(1, color='r', ls=':'); ax2.set_ylabel('autovalor (linha vermelha = 1)'); ax2.grid(False)
ax[1].plot(range(1, len(cum)+1), cum*100, 'o-'); ax[1].axhline(90, color='r', ls='--'); ax[1].axvline(N_PC, color='r', ls='--')
ax[1].set_title('Variância acumulada'); ax[1].set_xlabel('nº de componentes'); ax[1].set_ylabel('%')
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------------------
# 2) Interpretação: cargas (correlação feature × PC) e leitura automática
# ---------------------------------------------------------------------------
cargas = pd.DataFrame(pca.components_.T * np.sqrt(pca.explained_variance_), index=FEATURES, columns=nomes_pc)
plt.figure(figsize=(9, 4.5)); sns.heatmap(cargas, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0, cbar_kws={'label': 'correlação feature × PC'})
plt.title('Cargas do PCA (correlação de cada feature com cada componente)'); plt.tight_layout(); plt.show()
for pc in nomes_pc[:N_PC]:
    top = cargas[pc].abs().sort_values(ascending=False).index[:3]
    print(f'{pc} ({var[int(pc[2:])-1]*100:.1f} %): ' + ', '.join(f'{f} ({cargas.loc[f, pc]:+.2f})' for f in top))

# comunalidade: quanto da variância de cada feature os N_PC primeiros PCs preservam
com = (cargas.iloc[:, :N_PC]**2).sum(axis=1).clip(upper=1).rename(f'preservada com {N_PC} PCs'); display(com.to_frame().round(3).T)

# ---------------------------------------------------------------------------
# 3) Estabilidade: os PCs do treino reaparecem em teste+validação?
#    (a) |cos| por componente  (b) sobreposição de SUBESPAÇO dos k primeiros PCs.
#    Se dois autovalores são quase iguais (ex.: PC2 e PC3), os PCs individuais "giram"
#    dentro do mesmo plano e o |cos| cai, mas o subespaço continua estável → use (b).
# ---------------------------------------------------------------------------
pca_ev = PCA(n_components=len(FEATURES), random_state=RS).fit(X[rng_pc.choice(idx_ev, size=min(200_000, len(idx_ev)), replace=False)])
cos = np.abs(np.sum(pca.components_ * pca_ev.components_, axis=1))
print('(a) |cos| por componente:', {n: round(float(c), 2) for n, c in zip(nomes_pc, cos)})
sub = {f'PC1-{k}': round(float(np.linalg.norm(pca.components_[:k] @ pca_ev.components_[:k].T)**2 / k), 3) for k in range(1, len(FEATURES))}
print('(b) sobreposição de subespaço (1 = idêntico):', sub)

# ---------------------------------------------------------------------------
# 4) Escores (PC1..PC7) para TODAS as células, em lotes
# ---------------------------------------------------------------------------
Z = np.empty((len(X), len(FEATURES)), dtype='float32')
for i in range(0, len(X), 400_000):
    Z[i:i+400_000] = pca.transform(X[i:i+400_000])

# ---------------------------------------------------------------------------
# 5) Biplot + centróides litológicos no plano PC1 × PC2
# ---------------------------------------------------------------------------
am = rng_pc.choice(len(X), size=60_000, replace=False)
fig, ax = plt.subplots(1, 2, figsize=(15, 6.5))
hb = ax[0].hexbin(Z[am, 0], Z[am, 1], gridsize=70, bins='log', cmap='Greys', mincnt=1)
esc = 0.9 * np.abs(Z[am, :2]).max() / np.abs(cargas.iloc[:, :2].values).max() * 0.5
for f in FEATURES:
    ax[0].arrow(0, 0, cargas.loc[f, 'PC1']*esc, cargas.loc[f, 'PC2']*esc, color='crimson', head_width=.08, length_includes_head=True)
    ax[0].text(cargas.loc[f, 'PC1']*esc*1.1, cargas.loc[f, 'PC2']*esc*1.1, f, color='crimson', fontsize=9, ha='center')
ax[0].set_xlabel(f'PC1 ({var[0]*100:.1f} %)'); ax[0].set_ylabel(f'PC2 ({var[1]*100:.1f} %)'); ax[0].set_title('Biplot (densidade de células + vetores das features)')
cent = pd.DataFrame(Z[idx_ev, :3]).groupby(lito[idx_ev]).median(); cent.columns = ['PC1', 'PC2', 'PC3']
ax[1].hexbin(Z[am, 0], Z[am, 1], gridsize=70, bins='log', cmap='Greys', mincnt=1, alpha=.35)
ax[1].scatter(cent['PC1'], cent['PC2'], s=90, c='tab:blue', edgecolor='k', zorder=3)
for nome, r in cent.iterrows(): ax[1].text(r['PC1'], r['PC2'] + .08, nome, fontsize=8, ha='center')
ax[1].set_xlabel('PC1'); ax[1].set_ylabel('PC2'); ax[1].set_title('Mediana de cada grupo litológico no plano PC1 × PC2 (teste+validação)')
plt.tight_layout(); plt.show()

# ---------------------------------------------------------------------------
# 6) Mapas dos escores PC1–PC3 e composição RGB (R=PC1, G=PC2, B=PC3)
# ---------------------------------------------------------------------------
def _rast(v):
    R = np.full(SHAPE, np.nan, dtype='float32'); R[iy_v, ix_v] = v; return R
def _norm(R, p=(2, 98)):
    lo, hi = np.nanpercentile(R[::4, ::4], p); return np.clip((R - lo) / (hi - lo), 0, 1)
RP = [_rast(Z[:, i]) for i in range(3)]
fig, axes = plt.subplots(1, 3, figsize=(21, 7))
for i, ax_ in enumerate(axes):
    lo, hi = np.nanpercentile(RP[i][::4, ::4], [2, 98]); lim = max(abs(lo), abs(hi))
    im = ax_.imshow(RP[i], origin='lower', extent=EXTENT, cmap='RdBu_r', vmin=-lim, vmax=lim, interpolation='nearest')
    ax_.set_title(f'PC{i+1} ({var[i]*100:.1f} %)', fontweight='bold'); ax_.set_xlabel('UTM E (km)'); ax_.set_ylabel('UTM N (km)'); plt.colorbar(im, ax=ax_, shrink=.75)
plt.tight_layout(); plt.show()
RGB = np.dstack([_norm(r) for r in RP]); RGB[np.isnan(RGB)] = 1.0
plt.figure(figsize=(9, 9)); plt.imshow(RGB, origin='lower', extent=EXTENT, interpolation='nearest')
plt.title('Composição RGB dos 3 primeiros PCs (R=PC1, G=PC2, B=PC3)', fontweight='bold'); plt.xlabel('UTM E (km)'); plt.ylabel('UTM N (km)'); plt.show()
del RP, RGB

# ---------------------------------------------------------------------------
# 7) Clusterização no espaço dos PCs: o PCA ajuda ou atrapalha?
#    (mesma amostra, mesmo K; compara com o modelo nas 7 features originais)
# ---------------------------------------------------------------------------
def nmi_ari(lab): return normalized_mutual_info_score(lito[idx_ev], lab[idx_ev]), adjusted_rand_score(lito[idx_ev], lab[idx_ev])
idx_fit_pc = rng_pc.choice(idx_tr, size=50_000, replace=False)
lin = []
for nome, F in {f'7 features originais': X, f'PCA {N_PC} PCs': Z[:, :N_PC], 'PCA 3 PCs': Z[:, :3],
                f'PCA {N_PC} PCs branqueado': Z[:, :N_PC] / np.sqrt(pca.explained_variance_[:N_PC])}.items():
    km_ = KMeans(K_PC, n_init=5, random_state=RS).fit(F[idx_fit_pc]); l_km = km_.predict(F)
    gm_ = GaussianMixture(K_PC, covariance_type='full', n_init=2, random_state=RS).fit(F[idx_fit_pc]); l_gm = gm_.predict(F)
    lin.append({'espaço': nome, 'KM NMI': nmi_ari(l_km)[0], 'KM ARI': nmi_ari(l_km)[1], 'GMM NMI': nmi_ari(l_gm)[0], 'GMM ARI': nmi_ari(l_gm)[1]})
display(pd.DataFrame(lin).set_index('espaço').round(3))

# ---------------------------------------------------------------------------
# 8) (Opcional) DBSCAN nos 3 primeiros PCs — com menos dimensões o eps fica mais estável
# ---------------------------------------------------------------------------
RODAR_DBSCAN_PCA = True
if RODAR_DBSCAN_PCA:
    Zs = Z[rng_pc.choice(idx_tr, size=40_000, replace=False), :3]; y_s = None
    t = []
    for eps in (0.2, 0.3, 0.4, 0.5, 0.7):
        l = DBSCAN(eps=eps, min_samples=20, n_jobs=-1).fit_predict(Zs)
        n_cl = len(set(l)) - (1 if -1 in l else 0)
        t.append({'eps': eps, 'clusters': n_cl, 'ruído (%)': round((l == -1).mean()*100, 1),
                  'maior cluster (%)': round(np.bincount(l[l >= 0]).max()/len(l)*100, 1) if n_cl else 0})
    display(pd.DataFrame(t))
