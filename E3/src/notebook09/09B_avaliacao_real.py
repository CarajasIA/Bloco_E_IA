# ===== E3 · Notebook 09 (parte B): validação em dado MT real (Georgina, Geoscience Australia) =====
import os, sys, re, glob, time, pickle, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
warnings.filterwarnings('ignore')
B9 = '/mnt/user-data/outputs/E3_MT_09'
for p in ('/mnt/user-data/outputs/E3_MT_03', '/mnt/user-data/outputs/E3_MT_05'):
    if p not in sys.path: sys.path.insert(0, p)
import real_mt, e3inv, distribuicao
from mtutil import MTSystem, add_noise, to_features, rho_phase, make_depth_grid, MU0
from waitt import wait_torch
torch.set_num_threads(2)
S9 = MTSystem(f_min=0.01, f_max=300.0); grid_thk, z_top, z_mid = make_depth_grid()
DD = f'{B9}/data_mt_banda'; DS = {n: dict(np.load(f'{DD}/{n}.npz')) for n in ('train', 'val', 'test')}
def noisy(Z, seed):
    Zn, sg = add_noise(Z, S9, np.random.default_rng(seed)); return to_features(Zn, S9.freqs), Zn, sg
tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
class CNN1D(nn.Module):
    def __init__(s, nf=30, d_out=40, c=(32, 64, 64), n_out=None):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(2, c[0], 3, padding=1), nn.GELU(), nn.Conv1d(c[0], c[1], 3, padding=1), nn.GELU(), nn.MaxPool1d(2), nn.Conv1d(c[1], c[2], 3, padding=1), nn.GELU())
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(c[2]*(nf//2), 256), nn.GELU(), nn.Linear(256, n_out or d_out))
    def forward(s, x): return s.head(s.conv(x[:, :60].reshape(-1, 2, 30)))
class Net(nn.Module):
    def __init__(s, core, mu, sd):
        super().__init__(); s.core = core; s.register_buffer('mu', tt(mu)); s.register_buffer('sd', tt(sd))
    def forward(s, F): return s.core((F - s.mu)/s.sd)
NORM = pickle.load(open(f'{B9}/cache09/normalizacao.pkl', 'rb'))
def load(kind, seed):
    n = Net(CNN1D(n_out=80 if kind == 'nll_phys' else None), NORM['MU'], NORM['SD']); n.load_state_dict(torch.load(f'{B9}/cache09/{kind}_{seed}.pt', weights_only=False)['state']); return n.eval()
def predict(net, F):
    with torch.no_grad(): return net(tt(np.atleast_2d(F))).numpy()
CNN, PHY, ENS = load('mse', 0), load('phys', 0), [load('nll_phys', s) for s in range(5)]
def deep_ens(F):
    Q = np.stack([predict(n, F) for n in ENS]); mu, var = Q[:, :, :40], np.exp(np.clip(Q[:, :, 40:], -9, 3)); return mu.mean(0), np.sqrt(mu.var(0) + var.mean(0))
def chi2(Ylog, Z, sg):
    with torch.no_grad(): Zp = wait_torch(torch.as_tensor(np.atleast_2d(Ylog).astype(np.float64)).clamp(-1, 5), grid_thk[:-1], S9.freqs).numpy()
    return 0.5*(np.mean(((Z.real - Zp.real)/sg)**2, -1) + np.mean(((Z.imag - Zp.imag)/sg)**2, -1)), Zp
# ---------- estações reais ----------
RI = pickle.load(open(f'{B9}/cache09/real_inv_padrao.pkl', 'rb')); REAL, INV = RI['REAL'], RI['INV']; NOMES = list(REAL)
def dms(s):
    v = [float(x) for x in s.split(':')]; sg = -1 if s.strip().startswith('-') else 1; return sg*(abs(v[0]) + (v[1] if len(v) > 1 else 0)/60 + (v[2] if len(v) > 2 else 0)/3600)
POS = {}
for nm in NOMES:
    t = open(f'{B9}/dados_reais/georgina/{nm}.edi').read(); POS[nm] = (dms(re.search(r'\bLAT=(\S+)', t).group(1)), dms(re.search(r'\bLONG=(\S+)', t).group(1)))
lat0, lon0 = POS[NOMES[0]]
DIST = {nm: float(np.hypot((POS[nm][0]-lat0)*111.19, (POS[nm][1]-lon0)*111.19*np.cos(np.radians(lat0)))) for nm in NOMES}
FR = np.stack([REAL[nm]['F'] for nm in NOMES]); ZR = np.stack([REAL[nm]['Z'] for nm in NOMES]); SGR = np.stack([REAL[nm]['sg'] for nm in NOMES])
# ---------- (1) checagem de distribuição por PCA (mesma do notebook 05, ajustada na nova banda) ----------
Ftr = noisy(DS['train']['Z'], 5000)[0]; Fva = noisy(DS['val']['Z'], 999)[0]; Fte, Zte, sgte = noisy(DS['test']['Z'], 1000)
CHK = distribuicao.ChecagemDistribuicao(0.99).ajustar(Ftr, Fva)
esc_real = CHK.escore(FR); esc_test = CHK.escore(Fte)
print(f'PCA: k = {CHK.k} componentes | teste sintético marcado: {np.mean(esc_test > 1):.3f} | estações reais marcadas: {int((esc_real > 1).sum())} de {len(NOMES)}')
# ---------- (2) redes genéricas, inversão padrão e rede → inversão ----------
t0 = time.perf_counter(); P_CNN = predict(CNN, FR); t_cnn = (time.perf_counter() - t0)/len(NOMES)
P_PHY = predict(PHY, FR); P_ENS, S_ENS = deep_ens(FR)
P_INV = np.stack([INV[nm]['log10rho'] for nm in NOMES]); DOI = np.array([INV[nm]['doi'] for nm in NOMES])
RN = {}
for i, nm in enumerate(NOMES):
    RN[nm] = e3inv.invert(ZR[i], SGR[i], m0_log10=P_PHY[i], mref_log10=P_PHY[i], system=S9)
P_RN = np.stack([RN[nm]['log10rho'] for nm in NOMES])
ra_r, _ = rho_phase(ZR, S9.freqs); P_HS = np.repeat(np.log10(ra_r).mean(1, keepdims=True), 40, 1)
MODELOS = {'semi-espaço': P_HS, 'CNN 1D': P_CNN, 'CNN 1D + física': P_PHY, 'ensemble profundo + física': P_ENS, 'inversão padrão': P_INV, 'rede → inversão': P_RN}
CHI = {k: chi2(v, ZR, SGR)[0] for k, v in MODELOS.items()}
RESP = {k: chi2(v, ZR, SGR)[1] for k, v in MODELOS.items()}
# conferência: χ² da inversão pela recursão de Wait = χ² do SimPEG
print('χ² da inversão (Wait × SimPEG):', np.round(CHI['inversão padrão'], 2), np.round([INV[nm]['chi2'] for nm in NOMES], 2))
TAB = pd.DataFrame({k: v for k, v in CHI.items()}, index=NOMES)
TAB['escore PCA'] = esc_real; TAB['distância (km)'] = [DIST[nm] for nm in NOMES]
TAB['iterações inversão'] = [INV[nm]['iters'] for nm in NOMES]; TAB['iterações rede → inversão'] = [RN[nm]['iters'] for nm in NOMES]
TAB['tempo inversão (s)'] = [INV[nm]['time_s'] for nm in NOMES]; TAB['tempo rede → inversão (s)'] = [RN[nm]['time_s'] for nm in NOMES]
# concordância com a inversão padrão (log10 ρ) e σ do ensemble, até 5 km e acima da DOI
M5 = z_mid[None] <= np.minimum(DOI, 5000)[:, None]; M5[:, 0] = True
rms = lambda a, b: np.sqrt(((a - b)**2*M5).sum(1)/M5.sum(1))
for k in ('CNN 1D', 'CNN 1D + física', 'ensemble profundo + física', 'rede → inversão'): TAB[f'dif. p/ inversão: {k}'] = rms(MODELOS[k], P_INV)
TAB['σ ensemble (0–5 km)'] = (S_ENS*M5).sum(1)/M5.sum(1)
TAB['inversão dentro de ±2σ (fração)'] = ((np.abs(P_INV - P_ENS) <= 2*S_ENS)*M5).sum(1)/M5.sum(1)
TAB.to_csv(f'{B9}/validacao_real_georgina.csv'); TAB.to_csv('validacao_real_georgina.csv')
RES = pd.DataFrame({'χ² mediano': {k: np.median(v) for k, v in CHI.items()}, 'χ² ≤ 2 (estações)': {k: int((v <= 2).sum()) for k, v in CHI.items()},
                    'tempo por estação (s)': {'CNN 1D': t_cnn, 'CNN 1D + física': t_cnn, 'ensemble profundo + física': 5*t_cnn, 'inversão padrão': float(np.median(TAB['tempo inversão (s)'])), 'rede → inversão': float(np.median(TAB['tempo rede → inversão (s)']))}})
RES.to_csv(f'{B9}/resumo_real_georgina.csv'); RES.to_csv('resumo_real_georgina.csv')
pd.set_option('display.width', 250); print(TAB.round(2).T.to_string()); print(RES.round(4).to_string())
pickle.dump(dict(MODELOS=MODELOS, S_ENS=S_ENS, CHI=CHI, RESP=RESP, DOI=DOI, DIST=DIST, POS=POS, NOMES=NOMES, esc_real=esc_real, esc_test=esc_test, RN=RN,
                 pcs_tr=CHK.componentes(Ftr[:3000])[:, :2], pcs_real=CHK.componentes(FR)[:, :2]), open(f'{B9}/cache09/parteB.pkl', 'wb'))
