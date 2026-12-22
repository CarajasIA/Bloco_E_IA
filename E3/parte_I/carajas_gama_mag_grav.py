# -*- coding: utf-8 -*-
"""Carajás — Gama + Mag + Grav (versão script; células marcadas com # %%)."""

# %% [markdown]
# # Carajás — Análise integrada Gamaespectrometria + Magnetometria + Gravimetria
#
# Este notebook repete, para o **novo dado integrado** (gama + mag + grav em grade regular de 125 m), toda a sequência do seu notebook original (EDA → limpeza → multivariada → mapas → K-means → GMM → suavização espacial), e acrescenta o que muda quando entram **magnetometria e gravimetria**:
#
# | Etapa | Conteúdo |
# |---|---|
# | 0 | Setup |
# | 1 | **Carregamento** do `csv.gz` |
# | 2 | Controle de qualidade e estrutura da grade |
# | 3 | Estatística básica |
# | 4 | Distribuições univariadas |
# | 5 | Limpeza e transformações |
# | 6 | **Engenharia de atributos** (razões gama, derivadas de mag e grav) |
# | 7 | Análise multivariada |
# | 8 | Mapas e integração visual (RGB, Fator F) |
# | 9 | **Escolha dos atributos** (discussão + evidência quantitativa) |
# | 10 | Preparação para aprendizado não supervisionado |
# | 11 | K-means |
# | 12 | GMM |
# | 13 | Suavização espacial, comparação com litologia e conclusões |
#
# > **Convenção:** nada de `grupo_litologico`, `dominio_kmeans` ou `dominio_gmm` entra como *feature*. A litologia é usada apenas como **validação externa** (e nunca como "verdade absoluta").

# %% [markdown]
# ## Etapa 0 — Setup

# %%
import gc, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import ndimage as ndi, stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (silhouette_score, davies_bouldin_score, calinski_harabasz_score,
                             adjusted_rand_score, normalized_mutual_info_score,
                             f1_score, accuracy_score)

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 110
RS = 42           # semente global
CELL = 125.0      # tamanho da célula (m)

# >>> AJUSTE AQUI <<<
# Colab (Drive):  DATA_PATH = '/content/drive/MyDrive/celulas_regiao_intersecao.csv.gz'
# Colab (upload): DATA_PATH = '/content/celulas_regiao_intersecao_csv.gz'
DATA_PATH = '/mnt/user-data/uploads/celulas_regiao_intersecao_csv.gz'

# %% [markdown]
# ## Etapa 1 — Carregamento do `csv.gz`
#
# Pontos de atenção do arquivo (descobertos na inspeção):
#
# 1. **BOM UTF-8** no início do arquivo: sem `encoding='utf-8-sig'` a primeira coluna vira `'\ufeffx_utm_m'`.
# 2. O `pandas` lê `.gz` direto; não precisa descompactar.
# 3. São **~4,06 milhões de linhas**. Ler tudo em `float64` + strings ocupa ~900 MB; com `float32` e `category` cai para ~200 MB (importante no Colab).
# 4. Colunas que **não são atributos geofísicos**: `conjunto` (treino/teste/validacao/descartado — split espacial pronto), `grupo_litologico` (rótulo externo), `dominio_kmeans`/`dominio_gmm` (resultados de outro processamento).
# 5. `mag` e `mag_1125` parecem idênticas — vamos **verificar** em vez de supor.

# %%
def carregar_celulas(path):
    f32 = ['K', 'eTh', 'eU', 'CT', 'mag', 'mag_1125', 'mag_1123n', 'grav', 'grav_fa']
    dtypes = {c: 'float32' for c in f32}
    dtypes.update({'x_utm_m': 'float64', 'y_utm_m': 'float64',
                   'conjunto': 'category', 'grupo_litologico': 'category',
                   'dominio_kmeans': 'int8', 'dominio_gmm': 'int8'})
    return pd.read_csv(path, encoding='utf-8-sig', dtype=dtypes)

t0 = time.time()
df = carregar_celulas(DATA_PATH)
print(f'Lido em {time.time()-t0:.1f}s | shape = {df.shape} | memória = {df.memory_usage(deep=True).sum()/1e6:.0f} MB')
display(df.head())
display(df.dtypes.to_frame('dtype').T)

# %%
# mag vs mag_1125: são a mesma coisa?
iguais = np.allclose(df['mag'], df['mag_1125'], equal_nan=True)
print('mag == mag_1125 ?', iguais)
if iguais:
    df = df.drop(columns='mag_1125')     # duplicata exata -> descartar
    print("→ 'mag_1125' removida (duplicata exata de 'mag').")

print('\nSplit espacial já existente:')
print(df['conjunto'].value_counts())
print('\nGrupos litológicos (validação externa):')
print(df['grupo_litologico'].value_counts())

# %% [markdown]
# **Interpretação do split:** `treino/teste/validacao` são blocos espaciais disjuntos e `descartado` parece ser uma zona‑tampão entre eles (hipótese razoável, confirme com quem gerou o arquivo). Usaremos isso assim: **ajusta-se scaler e modelos só no `treino`**, mede-se generalização em `teste`/`validacao`, e o **mapa final** é predito em todas as células.

# %% [markdown]
# ## Etapa 2 — Controle de qualidade e estrutura da grade
#
# Como as células estão numa **grade regular de 125 m**, cada atributo pode virar um *raster* 2D. Isso traz três vantagens em relação ao seu código original (que usa `scatter` ponto a ponto):
#
# * mapas muito mais rápidos (`imshow` em vez de `scatter` de 4 M pontos);
# * **derivadas espaciais** (gradientes, sinal analítico) viram operações simples sobre a matriz;
# * suavização espacial por filtro 2D (em vez de `NearestNeighbors` com kd-tree).

# %%
# índices de grade (linha/coluna) de cada célula
IX = np.rint((df['x_utm_m'].values - df['x_utm_m'].min()) / CELL).astype(np.int32)
IY = np.rint((df['y_utm_m'].values - df['y_utm_m'].min()) / CELL).astype(np.int32)
SHAPE = (int(IY.max()) + 1, int(IX.max()) + 1)

xmin, xmax = df['x_utm_m'].min()/1000, df['x_utm_m'].max()/1000
ymin, ymax = df['y_utm_m'].min()/1000, df['y_utm_m'].max()/1000
EXTENT = [xmin - CELL/2000, xmax + CELL/2000, ymin - CELL/2000, ymax + CELL/2000]

print('Grade (linhas x colunas):', SHAPE, '→ células possíveis:', SHAPE[0]*SHAPE[1])
print('Células no arquivo      :', len(df))
print('Duplicatas de coordenada:', df.duplicated(['x_utm_m', 'y_utm_m']).sum())
print(f'E: {xmin:.1f}–{xmax:.1f} km | N: {ymin:.1f}–{ymax:.1f} km')

def raster(v, dtype='float32', fill=np.nan):
    R = np.full(SHAPE, fill, dtype=dtype)
    R[IY, IX] = v
    return R

def mapa(ax, R, titulo, cmap='turbo', pct=(2, 98), label=None):
    lo, hi = np.nanpercentile(R[::4, ::4], pct)
    im = ax.imshow(R, origin='lower', extent=EXTENT, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_title(titulo, fontsize=10, fontweight='bold')
    ax.set_xlabel('UTM E (km)'); ax.set_ylabel('UTM N (km)')
    plt.colorbar(im, ax=ax, shrink=0.75, label=label)
    return im

def mapa_cat(ax, R, k, titulo, cmap='tab10', label='Domínio'):
    M = np.ma.masked_less(R, 0)
    im = ax.imshow(M, origin='lower', extent=EXTENT, cmap=plt.get_cmap(cmap, k),
                   vmin=-0.5, vmax=k - 0.5, interpolation='nearest')
    ax.set_title(titulo, fontsize=10, fontweight='bold')
    ax.set_xlabel('UTM E (km)'); ax.set_ylabel('UTM N (km)')
    cb = plt.colorbar(im, ax=ax, ticks=range(k), shrink=0.75); cb.set_label(label)
    return im

# %%
# Cobertura de dados válidos por método
cols_geof = ['K', 'eTh', 'eU', 'CT', 'mag', 'mag_1123n', 'grav', 'grav_fa']
nulos = pd.DataFrame({'NaN': df[cols_geof].isna().sum(),
                      'NaN (%)': (df[cols_geof].isna().mean() * 100).round(3)})
display(nulos)
print('Células com TODOS os 8 campos válidos:', int(df[cols_geof].notna().all(axis=1).sum()))

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
for ax, (c, t) in zip(axes, [('K', 'Gama (K)'), ('mag', 'Magnetometria'), ('grav', 'Gravimetria')]):
    ax.imshow(raster(df[c].notna().values, dtype='float32'), origin='lower', extent=EXTENT, cmap='Greys_r', vmin=0, vmax=1)
    ax.set_title(f'Cobertura: {t}'); ax.set_xlabel('UTM E (km)'); ax.set_ylabel('UTM N (km)')
plt.tight_layout(); plt.show()

# %% [markdown]
# **Leitura:** a cobertura é quase total (≤0,3 % de NaN) e praticamente coincidente entre os três métodos — o que torna a integração viável sem precisar descartar grandes áreas. Os NaN restantes ficam nas bordas/lacunas; as ~15 mil células com `dominio_*=0` no arquivo correspondem, aproximadamente, às células com algum dado ausente. Note também o **corredor sinuoso sem dados** (e um pequeno retângulo) que aparece em todos os mapas seguintes: ele é comum aos três métodos, provavelmente uma máscara de feição hidrográfica/corpo d'água ou área excluída — vale confirmar a origem com quem gerou a grade.

# %% [markdown]
# ## Etapa 3 — Estatística básica
#
# Mesma ideia do seu notebook (min, max, média, mediana, desvio, variância, nulos), em **uma função genérica** para todas as colunas. Acrescentei **IQR, assimetria (skew) e curtose**, que justificam as transformações das próximas etapas.
#
# > 🔧 **Observação sobre o código original:** na tabela `df_estatistica_base`, a linha `Nulos (%)` das colunas `Y`, `ALTURA`, `Kperc`... usa `isna().sum()*100` (contagem × 100) em vez de `isna().mean()*100` (só a coluna `X` está correta). Aqui isso está corrigido.

# %%
def tabela_estatistica(d, cols):
    s = d[cols].astype('float64')
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    out = pd.DataFrame({
        'min': s.min(), 'max': s.max(), 'média': s.mean(), 'mediana': s.median(),
        'desvio': s.std(), 'variância': s.var(), 'IQR': q3 - q1,
        'skew': s.skew(), 'curtose': s.kurt(),
        'NaN': s.isna().sum(), 'NaN (%)': s.isna().mean() * 100,
    })
    return out.T

pd.set_option('display.float_format', lambda v: f'{v:,.4f}')
pd.set_option('display.width', 220); pd.set_option('display.max_columns', 30)
display(tabela_estatistica(df, cols_geof))

# %% [markdown]
# **O que a tabela já diz:**
#
# * `K`, `eU`, `eTh`, `CT`: **assimetria positiva forte** (skew 1,3–2,6) e **curtose alta** (eU ≈ 13) → distribuições ~log-normais com cauda direita. Isso justifica `log10` antes de clusterizar.
# * Há **valores negativos** em K, eU, eTh e CT (ruído de correção de fundo/baixa contagem): `log` exige tratar isso (Etapa 5).
# * `mag`: média ≈ 29 nT, desvio ≈ 190 nT, mínimo **−8786** e máximo **+7158 nT** → caudas gigantes **nos dois sentidos**. `log` não serve (valores negativos); precisamos de outra transformação (Etapa 5).
# * `grav` (Bouguer, mGal) e `grav_fa` (ar livre): bem comportadas, sem outliers dramáticos.

# %% [markdown]
# ## Etapa 4 — Distribuições univariadas
#
# No original há ~8 blocos quase idênticos (um por canal). Aqui, uma função só, com as mesmas medidas: histograma (frequência), KDE (densidade), **média, mediana e moda**. A "moda" de uma variável contínua é instável com `Series.mode()`; uso o **pico da KDE**.

# %%
def hist_kde(ax, s, titulo, xlabel, q=(0.001, 0.999), bins=80):
    s = s.dropna()
    lo, hi = s.quantile(q[0]), s.quantile(q[1])
    sf = s[(s >= lo) & (s <= hi)]
    ax.hist(sf, bins=bins, color='#6C8EBF', alpha=0.45, edgecolor='#4F719C', linewidth=0.4)
    ax.set_ylabel('Frequência', color='#2B547E'); ax.set_xlabel(xlabel)
    ax2 = ax.twinx()
    kde = stats.gaussian_kde(sf.sample(min(40000, len(sf)), random_state=RS))
    xs = np.linspace(lo, hi, 400); ys = kde(xs)
    ax2.plot(xs, ys, color='#1B3F66', lw=2); ax2.set_ylabel('Densidade', color='#1B3F66'); ax2.grid(False)
    ax2.axvline(s.mean(), color='#D9534F', ls='--', lw=1.8, label=f'Média {s.mean():.2f}')
    ax2.axvline(s.median(), color='#2CA02C', ls='-', lw=1.8, label=f'Mediana {s.median():.2f}')
    ax2.axvline(xs[ys.argmax()], color='#F0AD4E', ls=':', lw=2.2, label=f'Moda(KDE) {xs[ys.argmax()]:.2f}')
    ax2.legend(fontsize=7, loc='upper right'); ax.set_title(titulo, fontsize=10, fontweight='bold')

vars_plot = [('K', 'K (%)'), ('eU', 'eU (ppm)'), ('eTh', 'eTh (ppm)'), ('CT', 'Contagem Total (µR/h)'),
             ('mag', 'Campo magnético (nT)'), ('mag_1123n', 'mag_1123n (nT)'),
             ('grav', 'Bouguer (mGal)'), ('grav_fa', 'Ar-livre (mGal)')]
fig, axes = plt.subplots(2, 4, figsize=(20, 9))
for ax, (c, xl) in zip(axes.ravel(), vars_plot):
    hist_kde(ax, df[c], f'Distribuição — {c}', xl)
plt.tight_layout(); plt.show()

# %%
# Boxplots (amostra de 300k células para ser rápido). Escala log nos canais positivos, symlog no mag.
amostra = df[cols_geof].sample(300_000, random_state=RS)
fig, axes = plt.subplots(1, 8, figsize=(22, 5))
for ax, c in zip(axes, cols_geof):
    sns.boxplot(y=amostra[c], ax=ax, color='skyblue', fliersize=1.5)
    ax.set_title(c, fontsize=10, fontweight='bold'); ax.set_ylabel('')
    ax.axhline(0, color='red', ls='--', lw=1)
    if c in ('K', 'eU', 'eTh', 'CT'): ax.set_yscale('symlog', linthresh=0.1)
    if c.startswith('mag'):           ax.set_yscale('symlog', linthresh=50)
plt.suptitle('Boxplots (log/symlog para gama e mag; linha vermelha = zero)', y=1.02)
plt.tight_layout(); plt.show()

# %% [markdown]
# **Conclusões da análise visual (resumo):**
#
# | Campo | Forma | Consequência |
# |---|---|---|
# | K, eU, eTh, CT | assimétricos à direita, outliers altos, valores ≤ 0 | `log10` após mascarar valores ≤ limiar |
# | mag, mag_1123n | simétricos em torno de ~0–40 nT, **caudas pesadas ±** | `arcsinh` (log "assinado") ou derivadas positivas (ASA) |
# | grav, grav_fa | quase simétricas, multimodais | padronização simples; sem log |
#
# O **Bouguer é claramente multimodal** (picos em torno de −78, −65 e −41 mGal) e o **eTh é bimodal** — bom sinal: indicam populações distintas (famílias de rocha com densidades/teores diferentes), exatamente o que um GMM consegue separar. (O ar-livre também é multimodal, em parte por refletir o relevo.)

# %% [markdown]
# ## Etapa 5 — Limpeza e transformações
#
# **Gama** — mesma regra do seu notebook original: `K < 0,05 → NaN`, `eU ≤ 0 → NaN`, `eTh ≤ 0 → NaN`. Acrescento a contagem de quanto é descartado, para você ter controle do custo da limpeza.
#
# **CT** — passa a ser usada **só para QC** (e não como feature): é uma soma ponderada de K, U e Th, portanto redundante (Etapa 7).
#
# **Mag** — o campo tem sinal e caudas enormes. Uso a transformação **`arcsinh(mag / s)`**: ≈ linear para |mag| ≪ s e ≈ logarítmica (com sinal) para |mag| ≫ s. Adotei `s = 50 nT` (≈ metade do IQR do campo), assim a zona "normal" fica linear e os extremos são comprimidos sem criar NaN.
#
# **Grav** — sem transformação (apenas padronização depois).

# %%
d = df[['x_utm_m', 'y_utm_m', 'K', 'eU', 'eTh', 'CT', 'mag', 'mag_1123n', 'grav', 'grav_fa',
        'conjunto', 'grupo_litologico']].copy()

n_val = len(d)
m_K  = d['K']   < 0.05
m_U  = d['eU']  <= 0
m_Th = d['eTh'] <= 0
print(f'K  < 0.05 : {m_K.sum():>8,}  ({m_K.mean()*100:.2f} %)')
print(f'eU <= 0   : {m_U.sum():>8,}  ({m_U.mean()*100:.2f} %)')
print(f'eTh<= 0   : {m_Th.sum():>8,}  ({m_Th.mean()*100:.3f} %)')

d.loc[m_K,  'K']   = np.nan
d.loc[m_U,  'eU']  = np.nan
d.loc[m_Th, 'eTh'] = np.nan
d.loc[d['CT'] <= 0, 'CT'] = np.nan
perdidas = d[['K', 'eU', 'eTh']].isna().any(axis=1).sum()
print(f'\nCélulas com algum canal gama inválido após limpeza: {perdidas:,} ({perdidas/n_val*100:.2f} %)')

# Mag: arcsinh
S_MAG = 50.0
d['mag_asinh'] = np.arcsinh(d['mag'] / S_MAG).astype('float32')

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(d['mag'].dropna().clip(-600, 600), bins=100, color='#6C8EBF'); axes[0].set_title('mag bruto (cortado em ±600 nT p/ visualizar)')
axes[1].hist(d['mag_asinh'].dropna(), bins=100, color='#2CA02C'); axes[1].set_title(f'arcsinh(mag/{S_MAG:.0f})')
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Etapa 6 — Engenharia de atributos
#
# Aqui está a diferença principal em relação ao notebook só-gama.
#
# ### 6.1 Gama: log-canais, razões e Fator F
# * `logK`, `logU`, `logTh` = `log10` dos canais limpos.
# * Razões (`Th/K`, `U/K`, `U/Th`) **em log** = *diferença* dos logs.
# * **Fator F de Efimov** = `K · eU / eTh` (indicador clássico de alteração hidrotermal potássica/uranífera).
#
# > ⚠️ Razões em log são **combinações lineares exatas** dos log-canais. Elas servem muito para **interpretar mapas**, mas **não acrescentam informação independente** a um K‑means/GMM que já tem `logK, logU, logTh` (mostro numericamente na Etapa 7).
#
# ### 6.2 Magnetometria: derivadas
# Calculadas no raster (FFT, com preenchimento de lacunas + borda espelhada):
# * **ASA** — amplitude do sinal analítico, `√(∂x²+∂y²+∂z²)`. É **positiva** (aceita log) e **pouco dependente da direção de magnetização**, o que é uma grande vantagem na latitude magnética baixa de Carajás.
# * **Tilt (TDR)** — `atan(∂z / |∇h|)`, limitado a ±90°. Excelente para **mapear contatos/lineamentos**, independe da amplitude.
# * *(Não uso RTP/redução ao polo: em baixa latitude magnética ela é instável e amplifica ruído na direção N–S. Se `mag` já vier reduzida ao polo, melhor ainda.)*
#
# ### 6.3 Gravimetria
# * `grav` = anomalia **Bouguer** (reflete contraste de densidade em subsuperfície).
# * `grav_fa` = **ar livre**; como `Bouguer = AL − 0,1119·h` (ρ = 2,67 g/cm³), a diferença `grav_fa − grav` carrega a **topografia**: `h_aprox = (grav_fa − grav)/0,1119`.
# * `grav_res` = resíduo (Bouguer − regional gaussiano de σ = 10 km) → realça corpos **rasos**.
# * `grav_hgm` = gradiente horizontal → realça **bordas** de corpos.

# %%
# ---------- 6.1 gama ----------
d['logK']  = np.log10(d['K']).astype('float32')
d['logU']  = np.log10(d['eU']).astype('float32')
d['logTh'] = np.log10(d['eTh']).astype('float32')
d['logTh_K'] = (d['logTh'] - d['logK']).astype('float32')   # = log10(eTh/K)
d['logU_K']  = (d['logU']  - d['logK']).astype('float32')   # = log10(eU/K)
d['logU_Th'] = (d['logU']  - d['logTh']).astype('float32')  # = log10(eU/eTh)
d['F_efimov'] = (d['K'] * d['eU'] / d['eTh']).astype('float32')

# ---------- funções de raster/FFT ----------
def preencher_nn(R):
    m = np.isnan(R)
    if not m.any(): return R.copy()
    idx = ndi.distance_transform_edt(m, return_distances=False, return_indices=True)
    return R[tuple(idx)]

def derivadas_fft(R, pad=256):
    A = np.pad(R, pad, mode='symmetric').astype(np.float32)
    ny, nx = A.shape
    kx = 2*np.pi*np.fft.fftfreq(nx, d=CELL).astype(np.float32)
    ky = 2*np.pi*np.fft.fftfreq(ny, d=CELL).astype(np.float32)
    KX, KY = np.meshgrid(kx, ky); KK = np.sqrt(KX**2 + KY**2)
    F = np.fft.fft2(A)
    gx = np.fft.ifft2(1j*KX*F).real; gy = np.fft.ifft2(1j*KY*F).real; gz = np.fft.ifft2(KK*F).real
    s = (slice(pad, -pad), slice(pad, -pad))
    return gx[s], gy[s], gz[s]

def deriv_mag(Rmag, sigma=1.0):
    mask = np.isnan(Rmag)
    F = ndi.gaussian_filter(preencher_nn(Rmag), sigma)      # suavização leve antes de derivar
    gx, gy, gz = derivadas_fft(F)
    asa  = np.sqrt(gx**2 + gy**2 + gz**2)
    tilt = np.degrees(np.arctan2(gz, np.sqrt(gx**2 + gy**2)))
    asa[mask] = np.nan; tilt[mask] = np.nan
    return asa.astype('float32'), tilt.astype('float32')

def deriv_grav(Rg, sigma_reg_km=10.0):
    mask = np.isnan(Rg)
    F = preencher_nn(Rg)
    res = F - ndi.gaussian_filter(F, sigma_reg_km*1000/CELL)
    gx, gy, _ = derivadas_fft(ndi.gaussian_filter(F, 1.0))
    hgm = np.sqrt(gx**2 + gy**2)
    res[mask] = np.nan; hgm[mask] = np.nan
    return res.astype('float32'), hgm.astype('float32')

# ---------- 6.2 / 6.3 ----------
R_mag  = raster(d['mag'].values)
R_grav = raster(d['grav'].values)
R_asa, R_tilt = deriv_mag(R_mag)
R_gres, R_ghgm = deriv_grav(R_grav)

d['ASA']      = R_asa[IY, IX]
d['TILT']     = R_tilt[IY, IX]
d['logASA']   = np.log10(d['ASA'].clip(lower=1e-4)).astype('float32')
d['grav_res'] = R_gres[IY, IX]
d['grav_hgm'] = R_ghgm[IY, IX]
d['logHGM']   = np.log10(d['grav_hgm'].clip(lower=1e-6)).astype('float32')
d['h_aprox']  = ((d['grav_fa'] - d['grav']) / 0.1119).astype('float32')   # topografia aproximada (m)

del R_mag, R_grav, R_asa, R_tilt, R_gres, R_ghgm; gc.collect()
display(d[['ASA', 'TILT', 'grav_res', 'grav_hgm', 'h_aprox']].describe().T)

# %%
fig, axes = plt.subplots(2, 3, figsize=(18, 13))
mapa(axes[0, 0], raster(d['mag_asinh'].values), 'Mag — arcsinh(mag/50)', cmap='RdBu_r', pct=(2, 98))
mapa(axes[0, 1], raster(d['logASA'].values),    'Mag — log10(Sinal Analítico)', cmap='magma', pct=(2, 99.5))
mapa(axes[0, 2], raster(d['TILT'].values),      'Mag — Tilt (°)', cmap='gray', pct=(2, 98))
mapa(axes[1, 0], raster(d['grav'].values),      'Grav — Bouguer (mGal)', cmap='turbo')
mapa(axes[1, 1], raster(d['grav_res'].values),  'Grav — Resíduo (σ=10 km)', cmap='RdBu_r', pct=(2, 98))
mapa(axes[1, 2], raster(d['h_aprox'].values),   'Topografia aprox. (m) = (AL−Bouguer)/0,1119', cmap='terrain', pct=(1, 99))
plt.tight_layout(); plt.show()

# %% [markdown]
# **Leituras úteis dos mapas:**
#
# * O **ASA** concentra o sinal nas fontes (mais "limpo" que o campo bruto); o **Tilt** desenha lineamentos/diques e contatos (aspecto "textura de rocha").
# * A **gravimetria é muito mais suave** que a gama: a autocorrelação entre células vizinhas é ≈ 0,999 — a resolução efetiva é de **quilômetros**, apesar da malha de 125 m (interpolada de dados mais esparsos). Isso é crucial: no clustering, a gravimetria define **blocos regionais**, enquanto gama/mag definem o **detalhe**.
# * O campo magnético bruto mostra grandes tendências de longo comprimento de onda (dezenas de km) que podem refletir geologia **e** nivelamento entre blocos de voo; o ASA, por ser uma derivada, é pouco sensível a isso — mais um motivo para preferi-lo na clusterização.
# * `h_aprox` produz um mapa de relevo coerente (platôs elevados ao sul/sudeste, ≈ 200–600 m), o que confirma a lógica da correção de Bouguer; mas ele é **geomorfologia**, não propriedade física da rocha (discutido na Etapa 9).

# %% [markdown]
# ## Etapa 7 — Análise multivariada
#
# ### 7.1 Correlação de Spearman (ρ)
# Spearman é adequada aqui (distribuições assimétricas, outliers naturais). Uso amostra de 500 mil células — a precisão do ρ praticamente não muda e a computação cai de minutos para segundos.

# %%
cand = ['logK', 'logU', 'logTh', 'CT', 'logTh_K', 'logU_K', 'logU_Th', 'mag_asinh', 'logASA', 'TILT',
        'grav', 'grav_fa', 'grav_res', 'logHGM', 'h_aprox']
S = d[cand].dropna().sample(500_000, random_state=RS)
corr = S.corr(method='spearman')
plt.figure(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, annot_kws={'size': 7}, square=True)
plt.title('Correlação de Spearman — todos os candidatos a atributo'); plt.tight_layout(); plt.show()

# %% [markdown]
# **O que o heatmap mostra (e como isso orienta a seleção):**
#
# * `grav` × `grav_fa`: **ρ ≈ 0,94** → praticamente a mesma informação; usar as duas é redundância (e injeta topografia). 
# * `CT` × `logTh`/`logU`: ρ ≈ 0,92 / 0,78 (CT é soma ponderada de K, U e Th) → redundante.
# * As razões `Th/K` e `U/K` têm ρ ≈ −0,70 com `logK`: uma razão herda a variabilidade do denominador (correlação espúria típica de razões) — mais um motivo para não usá-las como features.
# * `logU` × `logTh`: ρ ≈ 0,7 (esperado: U e Th se movem juntos). Mantém-se ambos por serem diagnósticos distintos (alteração/enriquecimento de U), mas sabendo que existe colinearidade moderada.
# * **Mag e grav são quase não-correlacionados com gama** (|ρ| ≲ 0,2) e entre si (~0,17) → **informação complementar**: é exatamente o que se quer para ganhar poder discriminativo.
# * `TILT` correlaciona com `mag_asinh` (0,46) e tem pouca relação com o resto.
# * `grav_res` × `grav` ≈ 0,4: complementares (o resíduo remove a tendência regional).
#
# ### 7.2 PCA nos log‑canais gama: a armadilha das razões
# No seu 3º modelo (GMM suavizado) as features eram `['Kperc','eU','eTh','THK_limpa','UTHRAZAO']` em `log10`. Como `log(Th/K) = logTh − logK` e `log(U/Th) = logU − logTh`, essas 5 colunas só têm **3 dimensões de informação**. Verificando:

# %%
G = d[['logK', 'logU', 'logTh']].dropna().sample(300_000, random_state=RS).astype('float64')
G5 = G.copy(); G5['logTh_K'] = G['logTh'] - G['logK']; G5['logU_Th'] = G['logU'] - G['logTh']
Z5 = (G5 - G5.mean()) / G5.std()
ev5 = np.sort(np.linalg.eigvalsh(np.cov(Z5.T)))[::-1]
print('Autovalores da matriz de covariância (5 features: K, U, Th, Th/K, U/Th — todas em log, padronizadas):')
print(np.round(ev5, 6))
print('Posto numérico =', np.linalg.matrix_rank(np.cov(Z5.T), tol=1e-8), '(de 5 colunas)')

pca = PCA().fit((G - G.mean()) / G.std())
print('\nPCA só com logK, logU, logTh:')
print(pd.DataFrame(pca.components_, columns=['logK', 'logU', 'logTh'], index=[f'PC{i+1}' for i in range(3)]).round(2))
print('Variância explicada (%):', (pca.explained_variance_ratio_ * 100).round(1))

# %% [markdown]
# Dois autovalores ≈ 0 ⇒ **posto 3**. Consequências práticas: (i) numa GMM `full` a covariância fica quase singular (o `reg_covar` do scikit-learn é que segura); (ii) no K-means/`RobustScaler` as razões apenas **dobram o peso** da direção K/U/Th. Por isso, **neste novo estudo, as razões ficam para interpretação, não para o clustering**.
#
# O PCA dos três log‑canais é interpretável: PC1 ≈ "radioatividade total" (tudo sobe junto), PC2/PC3 ≈ contrastes entre canais (razões).
#
# ### 7.3 Dispersões

# %%
Sx = d[['K', 'eU', 'eTh', 'mag_asinh', 'grav']].dropna().sample(400_000, random_state=RS)
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
pares = [('K', 'eTh', 'K (%) vs eTh (ppm) — alteração potássica × intemperismo', 'teal'),
         ('eU', 'eTh', 'eU vs eTh — enriquecimento anômalo de U', 'darkorange'),
         ('grav', 'eTh', 'Bouguer vs eTh — densidade × radioelementos', 'purple'),
         ('mag_asinh', 'grav', 'Mag (arcsinh) vs Bouguer — assinatura de corpos máficos?', 'crimson')]
for ax, (x, y, t, c) in zip(axes.ravel(), pares):
    hb = ax.hexbin(Sx[x], Sx[y], gridsize=70, bins='log', cmap='viridis', mincnt=1,
                   xscale='log' if x in ('K', 'eU') else 'linear', yscale='log' if y == 'eTh' else 'linear')
    ax.set_xlabel(x); ax.set_ylabel(y); ax.set_title(t, fontsize=10); plt.colorbar(hb, ax=ax, label='log10(contagem)')
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Etapa 8 — Mapas e integração visual
#
# ### 8.1 Mapas dos canais gama (percentis 2–98 %, como no original)

# %%
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
for ax, (c, t, l) in zip(axes, [('K', 'K (%)', '%'), ('eU', 'eU (ppm)', 'ppm'), ('eTh', 'eTh (ppm)', 'ppm')]):
    mapa(ax, raster(d[c].values), f'Mapa — {t}', cmap='turbo', label=l)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 8.2 Composição ternária RGB (R = K, G = eTh, B = eU) e alvos pelo Fator F de Efimov

# %%
def norm_p(R, p=(2, 98)):
    lo, hi = np.nanpercentile(R[::4, ::4], p)
    return np.clip((R - lo) / (hi - lo), 0, 1)

Rr, Rg_, Rb = norm_p(raster(d['K'].values)), norm_p(raster(d['eTh'].values)), norm_p(raster(d['eU'].values))
RGB = np.dstack([Rr, Rg_, Rb]); RGB[np.isnan(RGB)] = 1.0      # lacunas em branco

RF = raster(d['F_efimov'].values)
lim = np.nanpercentile(RF[::2, ::2], 98)
anom = (RF >= lim).astype('float32'); anom[np.isnan(RF)] = np.nan

fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
axes[0].imshow(RGB, origin='lower', extent=EXTENT, interpolation='nearest')
axes[0].set_title('Ternário RGB (R: K, G: eTh, B: eU)', fontweight='bold')
axes[1].imshow(np.where(np.isnan(RF), np.nan, 0.85), origin='lower', extent=EXTENT, cmap='Greys', vmin=0, vmax=1)
axes[1].imshow(np.ma.masked_less(anom, 0.5), origin='lower', extent=EXTENT, cmap='autumn', interpolation='nearest')
axes[1].set_title(f'Alvos Fator F = K·eU/eTh (> P98 = {lim:.2f})', fontweight='bold')
for ax in axes: ax.set_xlabel('UTM E (km)'); ax.grid(True, ls='--', alpha=.3)
axes[0].set_ylabel('UTM N (km)'); plt.tight_layout(); plt.show()
del RGB, Rr, Rg_, Rb, RF, anom; gc.collect()

# %% [markdown]
# ### 8.3 Integração visual **multi‑método**: gama (RGB) + relevo magnético (ASA) + gravimetria

# %%
from matplotlib.colors import LightSource
R_k, R_th, R_u = [norm_p(raster(d[c].values)) for c in ('K', 'eTh', 'eU')]
RGB = np.dstack([R_k, R_th, R_u]); RGB[np.isnan(RGB)] = 1.0
asa_n = norm_p(raster(d['logASA'].values), (5, 99.5)); asa_n = np.nan_to_num(asa_n, nan=0.5)
# sombreamento por sinal analítico: modula o brilho do RGB gama
RGB_s = np.clip(RGB * (0.55 + 0.6 * asa_n[..., None]), 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=True)
axes[0].imshow(RGB_s, origin='lower', extent=EXTENT, interpolation='nearest')
axes[0].set_title('RGB gama modulado pelo sinal analítico (magnético)', fontweight='bold')
mapa(axes[1], raster(d['grav'].values), 'Gravimetria Bouguer (mGal)', cmap='turbo')
axes[0].set_ylabel('UTM N (km)'); axes[1].set_ylabel('')
plt.tight_layout(); plt.show()
del RGB, RGB_s, R_k, R_th, R_u, asa_n; gc.collect()

# %% [markdown]
# ## Etapa 9 — Escolha dos atributos (a discussão central)
#
# Há dois tipos de argumento: **físico** (o que cada atributo mede) e **empírico** (o que ele realmente adiciona). Faço os dois.
#
# ### 9.1 Argumento físico — decisão por atributo
#
# | Método | Atributo | Decisão | Motivo |
# |---|---|---|---|
# | Gama | `K`, `eU`, `eTh` (em log) | ✅ **usar** | Radioelementos independentes; base do seu estudo original |
# | Gama | `CT` | ❌ só QC | Soma ponderada de K+U+Th → redundante (ρ alto com eTh) |
# | Gama | razões Th/K, U/K, U/Th | ⚪ interpretação | Combinações lineares dos log‑canais (posto 3); boas para mapas e diagramas |
# | Gama | Fator F | ⚪ interpretação | Indicador de alvo, não de domínio |
# | Mag | `mag` (= `mag_1125`) → `arcsinh` | ✅ **usar** | Amplitude do campo; caudas ± tratadas |
# | Mag | `mag_1123n` | ❌ | Outro levantamento do **mesmo campo**: ρ ≈ 0,9 com `mag`, diferença com desvio ~120 nT (níveis/nivelamento distintos). Usar os dois = redundância + ruído de costura |
# | Mag | **ASA** (sinal analítico, log) | ✅ **usar** | Positivo, independe da direção de magnetização; mede a "força" da fonte e sua proximidade da superfície; **complementa** `mag` (ρ ≈ −0,1) |
# | Mag | Tilt | ⚪ mapa de contatos | Limitado, muito "ruidoso" para clusterizar; ver 9.2 |
# | Grav | `grav` (Bouguer) | ✅ **usar** | Contraste de densidade — o **discriminante mais forte** (9.2) |
# | Grav | `grav_fa` | ❌ | ρ ≈ 0,94 com Bouguer; mistura topografia |
# | Grav | `grav_res` (alta-passa) | ✅ **usar** | Realça corpos rasos; complementa o Bouguer regional (ρ ≈ 0,4) |
# | Grav | `grav_hgm` | ⚪ mapa de bordas | Muito assimétrico, define fronteiras e não domínios |
# | Grav | `h_aprox` (topografia) | ⚠️ **opcional** | Ver 9.3 |
#
# ### 9.2 Argumento empírico — quanto cada atributo "ensina" sobre a litologia?
# Treino uma **Random Forest** para prever o `grupo_litologico` usando **só o split `treino`** e avalio no **`teste`** (blocos espaciais disjuntos → mede generalização geográfica, não memorização). Comparo conjuntos de atributos e, depois, a importância por permutação. (Atenção: isto **não** é o mapa final, é só um "termômetro" de qual informação existe.)

# %%
LITO_EXCL = ['OUTRAS']                       # grupo residual, sem significado geofísico
base = ['logK', 'logU', 'logTh', 'logTh_K', 'logU_K', 'logU_Th', 'mag_asinh', 'logASA', 'TILT',
        'grav', 'grav_res', 'logHGM', 'grav_fa', 'h_aprox']
ds = d.dropna(subset=base).copy()
ds = ds[ds['conjunto'].isin(['treino', 'teste']) & ~ds['grupo_litologico'].isin(LITO_EXCL)]
ds['grupo_litologico'] = ds['grupo_litologico'].astype(str)
tr = ds[ds['conjunto'] == 'treino'].sample(100_000, random_state=1)
te = ds[ds['conjunto'] == 'teste'].sample(50_000, random_state=1)

conjuntos = {
 'Gama (logK,logU,logTh)'              : ['logK', 'logU', 'logTh'],
 'Gama + razões (redundante)'          : ['logK', 'logU', 'logTh', 'logTh_K', 'logU_K', 'logU_Th'],
 'Mag (asinh, ASA, Tilt)'              : ['mag_asinh', 'logASA', 'TILT'],
 'Grav (Bouguer, res, HGM)'            : ['grav', 'grav_res', 'logHGM'],
 'Gama + Mag'                          : ['logK', 'logU', 'logTh', 'mag_asinh', 'logASA', 'TILT'],
 'Gama + Grav'                         : ['logK', 'logU', 'logTh', 'grav', 'grav_res', 'logHGM'],
 'Gama + Mag + Grav'                   : ['logK', 'logU', 'logTh', 'mag_asinh', 'logASA', 'TILT', 'grav', 'grav_res', 'logHGM'],
 'Gama + Mag + Grav + AL + topografia' : ['logK', 'logU', 'logTh', 'mag_asinh', 'logASA', 'TILT', 'grav', 'grav_res', 'logHGM', 'grav_fa', 'h_aprox'],
}
def novo_rf(): return RandomForestClassifier(n_estimators=50, max_depth=14, min_samples_leaf=20,
                                             class_weight='balanced', n_jobs=-1, random_state=0)
rows = []
for nome, f in conjuntos.items():
    rf = novo_rf().fit(tr[f], tr['grupo_litologico']); p = rf.predict(te[f])
    rows.append((nome, len(f), accuracy_score(te['grupo_litologico'], p), f1_score(te['grupo_litologico'], p, average='macro')))
    print(f'{nome:40s} acc={rows[-1][2]:.3f}  F1-macro={rows[-1][3]:.3f}', flush=True)
res_rf = pd.DataFrame(rows, columns=['conjunto', 'n_feat', 'acc', 'F1_macro'])

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.barplot(data=res_rf, y='conjunto', x='F1_macro', color='#6C8EBF', ax=ax)
ax.set_title('Capacidade de prever litologia em blocos NÃO vistos (teste espacial)'); ax.set_xlabel('F1 macro'); ax.set_ylabel('')
for i, v in enumerate(res_rf['F1_macro']): ax.text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=9)
plt.tight_layout(); plt.show()

# %%
# Importância por permutação (F1 macro) no conjunto completo
f_all = conjuntos['Gama + Mag + Grav + AL + topografia']
rf = novo_rf().fit(tr[f_all], tr['grupo_litologico'])
sub = te.sample(15_000, random_state=2)
pi = permutation_importance(rf, sub[f_all], sub['grupo_litologico'], n_repeats=3, random_state=0,
                            scoring='f1_macro', n_jobs=-1)
imp = pd.Series(pi.importances_mean, f_all).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
cor = ['#2B547E' if f.startswith('log') and f in ('logK', 'logU', 'logTh') else
       '#C0392B' if f.startswith(('mag', 'logASA', 'TILT')) else '#2CA02C' for f in imp.index]
ax.barh(imp.index, imp.values, color=cor)
ax.set_title('Importância por permutação (queda de F1 ao embaralhar o atributo)')
ax.set_xlabel('Δ F1 macro  (azul = gama | vermelho = mag | verde = grav/topografia)')
plt.tight_layout(); plt.show()
display(imp.sort_values(ascending=False).round(4).to_frame('Δ F1'))

# %% [markdown]
# ### 9.3 O que os números dizem (e como decidir)
#
# 1. **Sinergia:** gama sozinho, mag sozinho e grav sozinho prevêem pouco (F1 macro ≈ 0,25 / 0,16 / 0,29); os **três juntos** chegam a ≈ 0,42 (cada método "vê" uma propriedade diferente: radioelementos, susceptibilidade, densidade). Quase todo o ganho vem de **gama + grav** (≈ 0,41); o mag acrescenta pouco (+0,01) quando a gravimetria já está presente.
# 2. Entre os atributos geofísicos, o **Bouguer é o mais informativo**, seguido do **Th** e do **resíduo gravimétrico**; `mag_asinh` tem importância moderada e `ASA`, `K` e `U` importâncias pequenas *para prever litologia*. (Isso não torna K e U dispensáveis: eles distinguem alteração/enriquecimento, que é outra pergunta.)
# 3. **Razões gama não ajudam** (o RF mal muda ao adicioná-las), confirmando a análise de posto.
# 4. **Tilt tem importância ≈ 0** para discriminar litologia → fora da clusterização (continua sendo ótimo para *desenhar contatos*). `logHGM` mostra alguma importância (≈ 0,03), mas por ser derivado do próprio Bouguer descreve *bordas*, não o interior dos domínios; também fica de fora e vai para os mapas de contato.
# 5. **Cuidado com `grav_fa` + `h_aprox`:** o salto de desempenho ao incluí-los (F1 ≈ 0,42 → 0,51) é **real, mas enganoso**. Eles descrevem **relevo**: rochas resistentes (platôs de BIF/vulcânicas) sustentam relevo, então o relevo "vaza" informação litológica. Isso é útil para prever litologia, mas **não é propriedade física da rocha**: introduzido num clustering, ele passa a gerar domínios de *geomorfologia* (platô × planície) e a mascarar domínios geofísicos. Recomendo **não usar na clusterização principal**; use `h_aprox` como camada de apoio na interpretação (ou como análise de sensibilidade).
#
# ### 9.4 Conjunto escolhido para o K-means e o GMM
#
# > **`FEATURES = [logK, logU, logTh, mag_asinh, logASA, grav, grav_res]`** (7 atributos: 3 gama + 2 mag + 2 grav)
#
# Critério: um bloco **balanceado** por método (gama 3, mag 2, grav 2), sem colinearidade perfeita, sem topografia, sem atributos de borda (Tilt, HGM) e com informação física complementar.
#
# *Caveat honesto:* a gravimetria tem resolução muito menor que gama/mag. Com os atributos padronizados e pesos iguais ela produz fronteiras mais "suaves/em blocos". Se quiser mais detalhe, teste reduzir o peso de `grav` (ex.: multiplicar a coluna padronizada por 0,7).

# %% [markdown]
# ## Etapa 10 — Preparação para o aprendizado não supervisionado
#
# * **Treino** dos modelos: células do `conjunto == 'treino'` (amostra, para caber na RAM e ser rápido).
# * **Padronização** (`StandardScaler`) ajustada **somente no treino** — evita vazamento de informação.
# * **Avaliação**: `teste` + `validacao` (blocos que o modelo nunca viu).
# * **Mapa final**: predição em **todas** as células válidas (inclusive as `descartado`).

# %%
FEATURES = ['logK', 'logU', 'logTh', 'mag_asinh', 'logASA', 'grav', 'grav_res']
K_FINAL = 7

valid = d[FEATURES].notna().all(axis=1).values
dv = d.loc[valid, FEATURES + ['conjunto', 'grupo_litologico']].reset_index(drop=True)
iy_v, ix_v = IY[valid], IX[valid]
print(f'Células válidas: {valid.sum():,} ({valid.mean()*100:.2f} %)')

conj = dv['conjunto'].astype(str).values
lito = dv['grupo_litologico'].astype(str).values
idx_tr = np.where(conj == 'treino')[0]
idx_ev = np.where(np.isin(conj, ['teste', 'validacao']) & (lito != 'OUTRAS'))[0]   # avaliação externa

rng = np.random.RandomState(RS)
idx_fit = rng.choice(idx_tr, size=60_000, replace=False)
scaler = StandardScaler().fit(dv.loc[idx_fit, FEATURES])
X = scaler.transform(dv[FEATURES]).astype('float32')
print('X (padronizado):', X.shape, '| média≈0:', np.abs(X[idx_fit].mean(0)).max().round(3), '| desvio≈1:', X[idx_fit].std(0).round(2))
idx_ev_s = rng.choice(idx_ev, size=min(40_000, len(idx_ev)), replace=False)   # amostra p/ métricas lentas

def metricas(labels, X_, idx_ev=idx_ev, idx_s=idx_ev_s):
    y = lito[idx_ev]
    return {'Silhouette': silhouette_score(X_[idx_s[:15_000]], labels[idx_s[:15_000]]),
            'Davies-Bouldin': davies_bouldin_score(X_[idx_s], labels[idx_s]),
            'Calinski-Harabasz': calinski_harabasz_score(X_[idx_s], labels[idx_s]),
            'NMI vs litologia': normalized_mutual_info_score(y, labels[idx_ev]),
            'ARI vs litologia': adjusted_rand_score(y, labels[idx_ev])}

def reordenar_por(labels, k, coluna='grav'):
    """Renumera domínios em ordem crescente de uma variável (rótulos reprodutíveis e legíveis)."""
    med = pd.Series(dv[coluna].values).groupby(labels).mean().sort_values()
    mp = {old: new for new, old in enumerate(med.index)}
    return np.vectorize(mp.get)(labels).astype('int8'), mp

# %% [markdown]
# ## Etapa 11 — K-means
#
# ### 11.1 Escolha de K (cotovelo, silhouette, concordância externa)
# No original, K = 8 foi fixado. Aqui varro K = 2…12 e olho três coisas: a inércia (cotovelo), a silhouette em dados de teste e o **NMI com a litologia** (informação externa). Lembre que silhouette/inércia **não são comparáveis** entre conjuntos de atributos de dimensões diferentes — só entre valores de K do mesmo conjunto.

# %%
Xfit = X[idx_fit]
ks = list(range(2, 13)); r_km = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=3, random_state=RS).fit(Xfit)
    lab = km.predict(X[idx_ev_s])
    r_km.append({'K': k, 'inércia': km.inertia_,
                 'silhouette': silhouette_score(X[idx_ev_s[:12_000]], lab[:12_000]),
                 'NMI vs litologia': normalized_mutual_info_score(lito[idx_ev_s], lab)})
r_km = pd.DataFrame(r_km); display(r_km.round(3))
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, c, t in zip(axes, ['inércia', 'silhouette', 'NMI vs litologia'], ['Cotovelo (inércia)', 'Silhouette (teste)', 'NMI com litologia (teste)']):
    ax.plot(r_km['K'], r_km[c], 'o-'); ax.axvline(K_FINAL, color='red', ls='--', alpha=.6); ax.set_title(t); ax.set_xlabel('K')
plt.tight_layout(); plt.show()

# %% [markdown]
# **Leitura:** a inércia cai suavemente, **sem cotovelo nítido** (típico de dados geofísicos contínuos: um *continuum*, não nuvens separadas). A silhouette é baixa (≈ 0,12–0,14 para K ≥ 3) e **decresce** com K, e o NMI com a litologia **cresce devagar e de forma monotônica** (≈ 0,065 → 0,13): o NMI sozinho sempre favoreceria K maior, então ele não escolhe K. Como critério de parcimônia uso o **BIC do GMM** (Etapa 12), cujo mínimo está em K = 8, com K = 7 praticamente equivalente (≈ 0,1 % de diferença). Adotei **K = 7**. É uma escolha *defensável*, não "a verdade" — teste K = 5, 8 e 10 e compare os mapas (basta mudar `K_FINAL`).
#
# ### 11.2 Modelo final

# %%
km = KMeans(n_clusters=K_FINAL, init='k-means++', n_init=10, random_state=RS).fit(Xfit)
lab_km_raw = km.predict(X).astype('int8')
lab_km, mp_km = reordenar_por(lab_km_raw, K_FINAL, 'grav')      # ordena por gravidade crescente
centros = pd.DataFrame(km.cluster_centers_[[k for k, _ in sorted(mp_km.items(), key=lambda kv: kv[1])]], columns=FEATURES)
centros.index.name = 'Domínio'

m_km = metricas(lab_km, X)
print(f'=== K-MEANS (K={K_FINAL}) — avaliação em teste+validação ===')
for k_, v in m_km.items(): print(f'{k_:20s}: {v:,.4f}')

# assinatura em unidades físicas (medianas por domínio)
d_v = pd.DataFrame({'Dominio': lab_km, 'K (%)': 10**dv['logK'], 'eU (ppm)': 10**dv['logU'], 'eTh (ppm)': 10**dv['logTh'],
                    'mag (nT)': np.sinh(dv['mag_asinh']) * S_MAG, 'ASA (nT/m)': 10**dv['logASA'], 'Bouguer (mGal)': dv['grav'],
                    'grav_res (mGal)': dv['grav_res']})
res_km = d_v.groupby('Dominio').median()
res_km['Área (%)'] = d_v.groupby('Dominio').size() / len(d_v) * 100
print('\n=== Assinatura geofísica (medianas) ==='); display(res_km.round(3))

# %%
R_km = np.full(SHAPE, -1, dtype='int8'); R_km[iy_v, ix_v] = lab_km
fig = plt.figure(figsize=(19, 9)); gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.3])
ax = fig.add_subplot(gs[:, 0]); mapa_cat(ax, R_km, K_FINAL, f'Domínios geofísicos — K-means (K={K_FINAL}) — Gama+Mag+Grav')
ax = fig.add_subplot(gs[0, 1])
sns.heatmap(centros, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, ax=ax, cbar_kws={'label': 'z-score'})
ax.set_title('Centróides (azul = baixo | vermelho = alto)')
ax = fig.add_subplot(gs[1, 1]); cmap = plt.get_cmap('tab10', K_FINAL)
b = ax.bar(res_km.index, res_km['Área (%)'], color=[cmap(i) for i in range(K_FINAL)], edgecolor='k')
for bar in b: ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3, f'{bar.get_height():.1f}%', ha='center', fontsize=9)
ax.set_title('Representatividade de cada domínio'); ax.set_xlabel('Domínio'); ax.set_ylabel('% das células')
ax.text(.97, .95, f"Silhouette {m_km['Silhouette']:.3f}\nDB {m_km['Davies-Bouldin']:.2f}\nNMI(lito) {m_km['NMI vs litologia']:.3f}",
        transform=ax.transAxes, ha='right', va='top', fontsize=9, bbox=dict(boxstyle='round', fc='whitesmoke', ec='gray'))
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Etapa 12 — GMM (Mixtura Gaussiana)
#
# Diferença conceitual vs K-means: o GMM modela cada domínio como uma **gaussiana com covariância própria** (formas elípticas, tamanhos diferentes) e entrega **probabilidades** de pertencimento → mapa de **incerteza**. Em dados geofísicos (domínios com variâncias muito diferentes) isso costuma ser mais realista que as esferas do K-means.
#
# ### 12.1 Escolha de K por BIC/AIC (em dados de teste)

# %%
Xg_fit = X[rng.choice(idx_tr, size=40_000, replace=False)]
Xg_te  = X[rng.choice(idx_ev, size=30_000, replace=False)]
r_gm = []
for k in ks:
    g = GaussianMixture(n_components=k, covariance_type='full', n_init=1, random_state=RS).fit(Xg_fit)
    r_gm.append({'K': k, 'BIC (teste)': g.bic(Xg_te), 'AIC (teste)': g.aic(Xg_te)})
r_gm = pd.DataFrame(r_gm); display(r_gm.round(0))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(r_gm['K'], r_gm['BIC (teste)'], 'o-', label='BIC'); ax.plot(r_gm['K'], r_gm['AIC (teste)'], 's--', label='AIC')
ax.axvline(K_FINAL, color='red', ls='--', alpha=.6); ax.set_xlabel('K'); ax.set_title('Critérios de informação (menor = melhor) — calculados em dados de teste'); ax.legend()
plt.tight_layout(); plt.show()
print('K com menor BIC (teste):', int(r_gm.loc[r_gm['BIC (teste)'].idxmin(), 'K']))

# %% [markdown]
# **Leitura:** BIC e AIC têm mínimo em K = 8; K = 7 fica a ≈ 0,1 % no BIC (≈ 550 644 vs 549 990), diferença desprezível. A curva é rasa entre K = 6 e 10: **não existe um número "certo" de domínios**, e 7 é uma escolha parcimoniosa.

# %% [markdown]
# ### 12.2 Modelo final, probabilidades e mapas

# %%
gmm = GaussianMixture(n_components=K_FINAL, covariance_type='full', max_iter=300, n_init=3, random_state=RS)
gmm.fit(X[rng.choice(idx_tr, size=50_000, replace=False)])

n = len(X); lab_gm_raw = np.empty(n, 'int8'); conf = np.empty(n, 'float32')
for i in range(0, n, 200_000):
    p = gmm.predict_proba(X[i:i+200_000]); lab_gm_raw[i:i+200_000] = p.argmax(1); conf[i:i+200_000] = p.max(1)
lab_gm, mp_gm = reordenar_por(lab_gm_raw, K_FINAL, 'grav')
ordem = [k for k, _ in sorted(mp_gm.items(), key=lambda kv: kv[1])]
medias = pd.DataFrame(gmm.means_[ordem], columns=FEATURES); medias.index.name = 'Domínio'

m_gm = metricas(lab_gm, X)
Xev = X[rng.choice(idx_ev, size=30_000, replace=False)]
print(f'=== GMM (K={K_FINAL}) — avaliação em teste+validação ===')
for k_, v in m_gm.items(): print(f'{k_:20s}: {v:,.4f}')
print(f"{'BIC (teste)':20s}: {gmm.bic(Xev):,.0f}\n{'AIC (teste)':20s}: {gmm.aic(Xev):,.0f}")

d_g = d_v.copy(); d_g['Dominio'] = lab_gm; d_g['Confiança (%)'] = conf * 100
res_gm = d_g.drop(columns='Confiança (%)').groupby('Dominio').median()
res_gm['Confiança média (%)'] = d_g.groupby('Dominio')['Confiança (%)'].mean()
res_gm['Área (%)'] = d_g.groupby('Dominio').size() / len(d_g) * 100
print('\n=== Assinatura geofísica GMM (medianas) ==='); display(res_gm.round(2))

# %%
R_gm = np.full(SHAPE, -1, dtype='int8'); R_gm[iy_v, ix_v] = lab_gm
R_conf = np.full(SHAPE, np.nan, dtype='float32'); R_conf[iy_v, ix_v] = conf * 100

fig = plt.figure(figsize=(22, 9)); gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.3])
ax = fig.add_subplot(gs[:, 0]); mapa_cat(ax, R_gm, K_FINAL, f'Domínios — GMM (K={K_FINAL})')
ax = fig.add_subplot(gs[:, 1]); mapa(ax, R_conf, 'Confiança da classificação (%)', cmap='viridis', pct=(1, 100), label='P(domínio)')
ax = fig.add_subplot(gs[0, 2]); sns.heatmap(medias, annot=True, fmt='.2f', cmap='RdYlBu_r', center=0, ax=ax, cbar_kws={'label': 'z-score'})
ax.set_title('Médias gaussianas (azul = baixo | vermelho = alto)')
ax = fig.add_subplot(gs[1, 2]); cmap = plt.get_cmap('tab10', K_FINAL)
b = ax.bar(res_gm.index, res_gm['Área (%)'], color=[cmap(i) for i in range(K_FINAL)], edgecolor='k')
for bar in b: ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + .3, f'{bar.get_height():.1f}%', ha='center', fontsize=9)
ax.set_title('Representatividade + confiança média'); ax.set_xlabel('Domínio'); ax.set_ylabel('% das células')
ax2 = ax.twinx(); ax2.plot(res_gm.index, res_gm['Confiança média (%)'], 'ko--'); ax2.set_ylim(40, 100); ax2.set_ylabel('Confiança média (%)'); ax2.grid(False)
plt.tight_layout(); plt.show()
print(f'Confiança global média: {conf.mean()*100:.1f} %  |  células com confiança < 60 %: {(conf < .6).mean()*100:.1f} %')

# %% [markdown]
# **Leitura:** a confiança média é ≈ 80 %, mas ≈ 21 % das células têm < 60 % — os domínios **se sobrepõem** (transições graduais), esperado em dados contínuos. Isso também explica a silhouette ≈ 0,01 do GMM: ela pressupõe clusters compactos e separados, o que não vale para gaussianas sobrepostas; para o GMM, **BIC/AIC e o mapa de confiança** são mais apropriados. Regiões amarelas (≈ 100 %) são blocos regionais bem definidos; as de baixa confiança (azul-escuro) são zonas de transição — boas candidatas a inspeção.

# %% [markdown]
# ## Etapa 13 — Suavização espacial, comparação com litologia e conclusões
#
# ### 13.1 Suavização espacial
# No original: moda dos 25 vizinhos mais próximos (kd-tree). Como a grade é regular, o equivalente exato e **muito mais rápido** é uma janela **5×5 (=25 células)**: conta-se, por classe, quantas células da janela pertencem a ela (`uniform_filter` sobre o indicador da classe) e escolhe-se a mais frequente.

# %%
def suavizar_moda(R_lab, k, size=5):
    best_val = np.full(R_lab.shape, -1, dtype='float32'); best = np.zeros(R_lab.shape, dtype='int8')
    for c in range(k):
        cont = ndi.uniform_filter((R_lab == c).astype('float32'), size=size, mode='nearest')
        m = cont > best_val; best[m] = c; best_val[m] = cont[m]
    best[R_lab < 0] = -1
    return best

R_gm_s = suavizar_moda(R_gm, K_FINAL, 5)
R_km_s = suavizar_moda(R_km, K_FINAL, 5)
lab_gm_s = R_gm_s[iy_v, ix_v]; lab_km_s = R_km_s[iy_v, ix_v]
print(f'GMM: {(lab_gm_s != lab_gm).mean()*100:.1f}% das células mudaram de classe com a suavização')
print(f'NMI vs litologia — GMM bruto: {normalized_mutual_info_score(lito[idx_ev], lab_gm[idx_ev]):.3f} → suavizado: {normalized_mutual_info_score(lito[idx_ev], lab_gm_s[idx_ev]):.3f}')
print(f'NMI vs litologia — K-means bruto: {normalized_mutual_info_score(lito[idx_ev], lab_km[idx_ev]):.3f} → suavizado: {normalized_mutual_info_score(lito[idx_ev], lab_km_s[idx_ev]):.3f}')

# mapa litológico de referência
cats = pd.Categorical(dv['grupo_litologico'].astype(str)); R_lit = np.full(SHAPE, -1, dtype='int8'); R_lit[iy_v, ix_v] = cats.codes
fig, axes = plt.subplots(1, 3, figsize=(24, 9), sharey=True)
mapa_cat(axes[0], R_lit, len(cats.categories), 'Referência: grupos litológicos (NÃO usados no ajuste)', cmap='tab10', label='')
cb = axes[0].images[0].colorbar; cb.set_ticks(range(len(cats.categories))); cb.set_ticklabels(cats.categories)
mapa_cat(axes[1], R_gm,   K_FINAL, 'GMM bruto (K=7) — ponto a ponto')
mapa_cat(axes[2], R_gm_s, K_FINAL, 'GMM suavizado (moda 5×5)')
plt.tight_layout(); plt.show()

# %% [markdown]
# **Leitura:** a janela 5×5 (≈ 600 m) altera ≈ 8,5 % das células e remove o ruído "sal e pimenta" sem destruir os contatos (o NMI sobe de ≈ 0,116 para ≈ 0,126). Comparando com a litologia há **correspondência regional clara em alguns blocos** (p.ex., o domínio 5 sobre as vulcânicas VUL_IRIRI ao sul, na execução de referência) e **discordâncias** em outros — esperado: domínios geofísicos não são unidades geológicas.

# %% [markdown]
# ### 13.2 Ganho de integrar mag + grav: comparação com a abordagem **só gama** (a do seu notebook original)
# Mesmos dados, mesmo K, mesmo split; muda apenas o conjunto de atributos. O NMI/ARI com a litologia é calculado **em blocos nunca vistos** (teste + validação).

# %%
def rodar(features, k=K_FINAL):
    sc = StandardScaler().fit(dv.loc[idx_fit, features]); Xa = sc.transform(dv[features]).astype('float32')
    km_ = KMeans(k, n_init=10, random_state=RS).fit(Xa[idx_fit]); l_km = km_.predict(Xa)
    gm_ = GaussianMixture(k, covariance_type='full', n_init=3, random_state=RS).fit(Xa[rng.choice(idx_tr, 50_000, replace=False)])
    l_gm = gm_.predict(Xa)
    y = lito[idx_ev]
    return {'KM  NMI': normalized_mutual_info_score(y, l_km[idx_ev]), 'KM  ARI': adjusted_rand_score(y, l_km[idx_ev]),
            'GMM NMI': normalized_mutual_info_score(y, l_gm[idx_ev]), 'GMM ARI': adjusted_rand_score(y, l_gm[idx_ev])}, l_gm

variantes = {'Só gama (K, eU, eTh)'              : ['logK', 'logU', 'logTh'],
             'Gama + Mag'                         : ['logK', 'logU', 'logTh', 'mag_asinh', 'logASA'],
             'Gama + Grav'                        : ['logK', 'logU', 'logTh', 'grav', 'grav_res'],
             'Gama + Mag + Grav (escolhido)'      : FEATURES,
             'Mag + Grav (sem gama)'              : ['mag_asinh', 'logASA', 'grav', 'grav_res']}
comp = {}
for nome, f in variantes.items():
    comp[nome], _ = rodar(f); print(nome, {k_: round(v, 3) for k_, v in comp[nome].items()}, flush=True)
comp = pd.DataFrame(comp).T
display(comp.round(3))
ax = comp[['KM  NMI', 'GMM NMI']].plot.barh(figsize=(9, 4.5), color=['#6C8EBF', '#2CA02C']); ax.set_xlabel('NMI com a litologia (teste+validação)')
ax.set_title('Efeito de cada combinação de métodos na concordância com a litologia'); plt.tight_layout(); plt.show()

# %% [markdown]
# **Leitura honesta dos resultados:**
#
# * Em *concordância com a litologia*, o ganho de acrescentar mag e grav ao gama é **modesto**: NMI ≈ 0,10 (só gama) → ≈ 0,12 (gama + grav, o melhor) e ≈ 0,10–0,11 com os três. Diferenças de ~0,01–0,02 com **uma única semente** estão no limite do que se esperaria de variação de amostragem — não as trate como ranking definitivo.
# * A **gravimetria** é o único método que melhora de forma consistente; o **mag não aumenta o NMI** quando adicionado ao gama. Isso é coerente com o termômetro supervisionado da Etapa 9, onde o mag só somava ≈ +0,01 de F1 sobre gama + grav.
# * Uma explicação provável (hipótese, não demonstrada aqui): o NMI é uma métrica global dominada pelas unidades extensas, enquanto a contribuição magnética é sobretudo de **corpos locais** (diques, intrusões máficas, formações ferríferas), que ocupam pouca área.
# * Limite estrutural: os grupos litológicos são **unidades geológicas**, não classes de resposta geofísica (cobertura, intemperismo, alteração). NMI ≈ 0,1 é típico; os domínios servem como **camada independente de interpretação**, não como substituto do mapa geológico.
# * **Decisão prática:** para *domínios regionais*, `Gama + Grav` é suficiente e igualmente defensável. Mantive `Gama + Mag + Grav` como padrão por ser o conjunto integrado que você pediu e por o mag trazer informação local pouco correlacionada com o resto — basta trocar `FEATURES` para comparar.

# %% [markdown]
# ### 13.3 Composição litológica de cada domínio GMM
# Cada linha soma 100 %: "de todas as células do domínio *i*, quantas % pertencem a cada grupo litológico". Um domínio "puro" tem uma coluna dominante; domínios misturados indicam que **geofísica e litologia mapeada nem sempre coincidem** (cobertura, alteração, litologias com resposta semelhante).

# %%
ct = pd.crosstab(pd.Series(lab_gm_s[idx_ev], name='Domínio GMM (suavizado)'), pd.Series(lito[idx_ev], name='Grupo litológico'), normalize='index') * 100
plt.figure(figsize=(12, 4.8)); sns.heatmap(ct, annot=True, fmt='.0f', cmap='Blues', cbar_kws={'label': '% do domínio'})
plt.title('Composição litológica por domínio geofísico (teste + validação)'); plt.tight_layout(); plt.show()

# %% [markdown]
# **Leitura (execução de referência):** o domínio 5 é o mais "puro" (≈ 58 % VUL_IRIRI) e o domínio 2 tem forte presença de COB_SILICICLASTICA (≈ 34 %); os demais são **mistos**. Atenção: VUL_IRIRI é a unidade mais extensa (≈ 28 % das células), então percentuais por linha tendem a destacá-la; para ver "onde cada litologia cai", normalize por coluna (`normalize='columns'`). Os números mudam um pouco com sementes/versões do scikit-learn.

# %%
# (Opcional) quão parecidos são os seus domínios com os que já existem no arquivo (dominio_kmeans / dominio_gmm)?
ref = df.loc[valid, ['dominio_kmeans', 'dominio_gmm']].reset_index(drop=True)
print('ARI  GMM novo (suav.) × dominio_gmm    do arquivo:', round(adjusted_rand_score(ref['dominio_gmm'], lab_gm_s), 3))
print('ARI  K-means novo     × dominio_kmeans do arquivo:', round(adjusted_rand_score(ref['dominio_kmeans'], lab_km), 3))
print('(Proveniência dos dominio_* do arquivo é desconhecida — comparação apenas informativa.)')

SALVAR = False     # True para exportar os rótulos por célula
if SALVAR:
    out = df.loc[valid, ['x_utm_m', 'y_utm_m']].reset_index(drop=True)
    out['dom_kmeans'] = lab_km; out['dom_gmm'] = lab_gm; out['dom_gmm_suav'] = lab_gm_s; out['confianca_gmm'] = conf
    out.to_csv('dominios_carajas_gama_mag_grav.csv.gz', index=False, compression='gzip')

