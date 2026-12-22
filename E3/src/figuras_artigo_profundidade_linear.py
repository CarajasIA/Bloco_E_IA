import glob as _glob, os, pathlib, sys, time, warnings
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib.pyplot as plt
BASE = '/mnt/user-data/outputs/E3_MT_03'; sys.path.insert(0, BASE); sys.path.insert(0, '/mnt/user-data/outputs/E3_MT_05')
from mtutil import MTSystem, ensure_data, add_noise, to_features, rho_phase, make_depth_grid, MU0, forward_Z, layered_to_grid, forward_grid
from waitt import wait_torch
import e3inv
torch.set_num_threads(2); S = MTSystem(); DS = ensure_data(f'{BASE}/data_mt'); grid_thk, z_top, z_mid = make_depth_grid()
def noisy(Z, seed):
    Zn, sg = add_noise(Z, S, np.random.default_rng(seed)); return to_features(Zn, S.freqs), Zn, sg
class CNN1D(nn.Module):
    def __init__(s, nf=30, d_out=40, c=(32, 64, 64), n_out=None):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv1d(2, c[0], 3, padding=1), nn.GELU(), nn.Conv1d(c[0], c[1], 3, padding=1), nn.GELU(), nn.MaxPool1d(2), nn.Conv1d(c[1], c[2], 3, padding=1), nn.GELU())
        s.head = nn.Sequential(nn.Flatten(), nn.Linear(c[2]*(nf//2), 256), nn.GELU(), nn.Linear(256, n_out or d_out))
    def forward(s, x): return s.head(s.conv(x[:, :60].reshape(-1, 2, 30)))
tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
class Net(nn.Module):
    def __init__(s, core, mu, sd):
        super().__init__(); s.core = core; s.register_buffer('mu', tt(mu)); s.register_buffer('sd', tt(sd))
    def forward(s, F): return s.core((F - s.mu)/s.sd)
Ftr = np.concatenate([noisy(DS['train']['Z'], 5000 + c)[0] for c in range(2)]); MU, SD = Ftr.mean(0), Ftr.std(0) + 1e-8
def load(f):
    ck = torch.load(f, weights_only=False); n = Net(CNN1D(), MU, SD); n.load_state_dict(ck['state']); return n.eval()
net_cnn, net_phys = load(f'{BASE}/cache03/CNN_1D_0_F.pt'), load(f'{BASE}/cache03/CNN_1D_+_física_0_F.pt')
def predict(net, F):
    with torch.no_grad(): return net(tt(F)).numpy()

# ---------- (A) exemplo de inversão, profundidade linear ----------
rho, thk = np.array([300., 20., 2000.]), np.array([500., 800.])
y = layered_to_grid(rho, thk, z_mid); Z = forward_Z(rho, thk, S); Zn, sg = add_noise(Z, S, np.random.default_rng(1)); F = to_features(Zn[None], S.freqs)
inv = e3inv.invert(Zn, sg); doi = e3inv.doi_mt(inv['sens'], Zn); pn = predict(net_phys, F)[0]
inv_n = e3inv.invert(Zn, sg, m0_log10=pn, mref_log10=pn)
m = z_mid <= doi; rm = lambda p: float(np.sqrt(np.mean((p[m] - y[m])**2)))
chi = lambda p: float(np.mean((np.abs(forward_grid(p, grid_thk, S) - Zn)/sg)**2))
print(f'DOI {doi:.0f} m | RMSE: inversão {rm(inv["log10rho"]):.3f} (χ² {inv["chi2"]:.2f}, {inv["iters"]} it) | CNN+física {rm(pn):.3f} (χ² {chi(pn):.2f}) | rede→inversão {rm(inv_n["log10rho"]):.3f} (χ² {inv_n["chi2"]:.2f}, {inv_n["iters"]} it)')
apply_figure_style(sizes=(9, 8, 7))
# Methods: inversao_exemplo.png
# 1. Modelo de 3 camadas: 300 Ω·m até 500 m, condutor de 20 Ω·m de 500 a 1300 m, 2000 Ω·m abaixo; MT sintético (SimPEG 1D, 30 frequências de 0,1 Hz a 10 kHz) com 5 % de ruído.
# 2. Inversão suave do SimPEG partindo de um semi-espaço; CNN 1D treinada com física na perda (λ = 0,03); inversão partindo da CNN (modelo inicial e de referência).
# 3. Painel a: perfis na grade fixa de 40 células, profundidade em escala linear (0 a 3 km); a DOI da inversão (mínimo entre sensibilidade e Bostick) fica abaixo do painel.
# 4. Painéis b e c: dado ruidoso (barras = 2σ) e resposta de cada modelo.
ze = np.r_[z_top, z_top[-1] + grid_thk[-1]]
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.15, 1.15], 'wspace': 0.42})
C = {'verdade': '#191919', 'inversão padrão': '#2B6CD4', 'CNN + física': '#C46F00', 'rede → inversão': '#8A4FD1'}
P = {'verdade': y, 'inversão padrão': inv['log10rho'], 'CNN + física': pn, 'rede → inversão': inv_n['log10rho']}
for k, p in P.items():
    ax[0].stairs(10**p, ze, orientation='horizontal', baseline=None, color=C[k], lw=2.2 if k == 'verdade' else 1.6)
if doi < 3000: ax[0].axhline(doi, color='#888888', ls='--', lw=1); ax[0].text(4, doi - 80, 'DOI', color='#666666', fontsize=7, va='bottom')
ax[0].set(xscale='log', ylim=(3000, 0), xlabel='ρ (Ω·m)', ylabel='profundidade (m)'); ax[0].set_xlim(3, 1e4)
ra_o, ph_o = rho_phase(Zn, S.freqs); e = 2*sg/np.abs(Zn)
ax[1].errorbar(S.freqs, ra_o, yerr=2*e*ra_o, fmt='o', ms=2.5, color='#191919', elinewidth=0.8, zorder=1)
ax[2].errorbar(S.freqs, ph_o, yerr=np.degrees(e), fmt='o', ms=2.5, color='#191919', elinewidth=0.8, zorder=1)
for k, p in P.items():
    if k == 'verdade': continue
    ra, ph = rho_phase(forward_grid(p, grid_thk, S), S.freqs); ax[1].plot(S.freqs, ra, color=C[k], lw=1.6); ax[2].plot(S.freqs, ph, color=C[k], lw=1.6)
ax[1].set(xscale='log', yscale='log', xlabel='frequência (Hz)', ylabel='ρ aparente (Ω·m)'); ax[2].set(xscale='log', xlabel='frequência (Hz)', ylabel='fase (°)')
for a in ax[1:]: a.set_xticks([0.1, 10, 1000], ['0,1', '10', '1k'])
for a, l in zip(ax, 'abc'): panel_letter(a, l, dx=-0.3)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=C[k], lw=2) for k in C] + [Line2D([], [], color='#191919', marker='o', ls='', ms=3)], list(C) + ['dado (±2σ)'], loc='lower center', ncol=5, bbox_to_anchor=(0.5, -0.06), handlelength=1.5, columnspacing=1.2)
fig.subplots_adjust(bottom=0.3); fig.savefig('inversao_exemplo.png'); print('A', {k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v}); plt.close(fig)

# ---------- (B) mapas de XAI, profundidade linear ----------
N_XAI, STEPS = 300, 32
Fx, Znx, _ = noisy(DS['test']['Z'], 1000); Fx, Znx = Fx[:N_XAI], Znx[:N_XAI]; Yx = DS['test']['y'][:N_XAI]
ra0, _ = rho_phase(Znx, S.freqs); DOIx = np.sqrt(ra0[:, 0]/(2*np.pi*S.freqs[0]*MU0))
def baseline_halfspace(F):
    B = F.copy(); B[:, :30] = F[:, :30].mean(1, keepdims=True); B[:, 30:] = 0.5; return B
def integrated_gradients(net, F, steps=STEPS):
    X0 = baseline_halfspace(F); a = (np.arange(steps) + 0.5)/steps
    Xs = tt(X0[None] + a[:, None, None]*(F - X0)[None]).reshape(-1, 60).requires_grad_(True); out = net(Xs); G = np.zeros((len(F), 40, 60))
    for k in range(40):
        g, = torch.autograd.grad(out[:, k].sum(), Xs, retain_graph=k < 39); G[:, k] = g.reshape(steps, len(F), 60).mean(0).numpy()
    return G*(F - X0)[:, None, :]
def physics_jacobian(Y):
    yv = torch.tensor(np.asarray(Y, np.float64), requires_grad=True); Zt = wait_torch(yv, grid_thk[:-1], S.freqs)
    w = torch.as_tensor(2*np.pi*S.freqs, dtype=torch.float64)
    feat = torch.cat([torch.log10(Zt.abs()**2/(w*MU0)), torch.rad2deg(torch.angle(Zt))/90], 1); J = np.zeros((len(Y), 60, 40))
    for j in range(60):
        g, = torch.autograd.grad(feat[:, j].sum(), yv, retain_graph=j < 59); J[:, j] = g.numpy()
    return J
def depth_freq_map(A):
    M = np.abs(A[:, :, :30]) + np.abs(A[:, :, 30:]); M = M.mean(0); return M/M.sum(1, keepdims=True)
t0 = time.time(); torch.manual_seed(123); net_rand = Net(CNN1D(), MU, SD).eval()
MAP = {'CNN treinada': depth_freq_map(integrated_gradients(net_cnn, Fx)), 'CNN aleatória (controle)': depth_freq_map(integrated_gradients(net_rand, Fx))}
JP = physics_jacobian(Yx); Jm = (np.abs(JP[:, :30, :]) + np.abs(JP[:, 30:, :])).mean(0).T; MAP['Física (jacobiano)'] = Jm/Jm.sum(1, keepdims=True)
zsel = z_mid <= np.median(DOIx); cor = lambda A, B: float(np.corrcoef(A[zsel].ravel(), B[zsel].ravel())[0, 1])
print(f'XAI em {time.time()-t0:.0f} s; correlação com o mapa físico: CNN {cor(MAP["CNN treinada"], MAP["Física (jacobiano)"]):.2f}, aleatória {cor(MAP["CNN aleatória (controle)"], MAP["Física (jacobiano)"]):.2f}; DOI mediana {np.median(DOIx):.0f} m')
PF = {k: 10**((M*np.log10(S.freqs)[None]).sum(1)) for k, M in MAP.items()}
lf = np.log10(S.freqs); fe = 10**np.r_[lf[0] - (lf[1]-lf[0])/2, (lf[1:] + lf[:-1])/2, lf[-1] + (lf[1]-lf[0])/2]; doi_med = float(np.median(DOIx))
# Methods: xai_mapas_linear.png
# 1. 300 sondagens do teste com ruído novo; gradientes integrados (32 passos, referência de semi-espaço) de cada célula de profundidade em relação às 60 entradas.
# 2. Peso de cada frequência = |IG de log10 ρa| + |IG da fase|, média nas 300 sondagens, cada profundidade normalizada para somar 1.
# 3. Mapa físico: |∂(log10 ρa, fase)/∂ log10 ρ| no modelo verdadeiro (recursão de Wait com autograd), tratado igual; controle: a mesma CNN com pesos aleatórios.
# 4. Profundidade em escala linear (0 a 10 km); linha branca: frequência média ponderada; tracejado: DOI mediana (Bostick).
fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw={'wspace': 0.08})
for a, k, l in zip(ax, ['CNN treinada', 'Física (jacobiano)', 'CNN aleatória (controle)'], 'abc'):
    pm = a.pcolormesh(fe, ze, MAP[k], cmap='viridis', vmin=0, vmax=0.25, shading='flat', rasterized=True)
    a.plot(PF[k], z_mid, color='white', lw=1.8); a.axhline(doi_med, color='white', ls='--', lw=1)
    a.set_xscale('log'); a.set_title(f'$\\bf{{{l}}}$  {k}', loc='left'); a.set_xticks([0.1, 10, 1000], ['0,1', '10', '1k']); a.set_xlabel('frequência (Hz)')
ax[0].set_ylim(10000, 0); ax[0].set_ylabel('profundidade (m)'); ax[0].text(0.13, doi_med - 250, 'DOI', color='white', fontsize=7)
cb = fig.colorbar(pm, ax=ax, fraction=0.03, pad=0.02, extend='max'); cb.set_label('peso da frequência')
fig.savefig('xai_mapas_linear.png'); print('B', {k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v}); plt.close(fig)