import glob as _glob, os, pathlib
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
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shutil
apply_figure_style(sizes=(9, 8, 7))
f = S9.freqs; zed = np.r_[0.0, np.cumsum(grid_thk)][:41]; zst = np.repeat(zed, 2)[1:-1]/1000
stair = lambda m: np.repeat(m, 2)
COL = {'obs': '#222222', 'inversão padrão': '#7a7a7a', 'CNN 1D + física': '#1D4E89', 'ensemble profundo + física': '#E07B39', 'rede → inversão': '#5FA8D3', 'CNN 1D + física (prior amplo)': '#2a9d8f'}
# ---------- Figura 1: dado e ajustes em três estações + perfis ----------
# Methods: real_curvas_ajuste.png
# 1. Três das nove estações reais de banda larga do levantamento Georgina (Geoscience Australia, 2009): impedância do determinante, reamostrada nas 30 frequências da rede (0,01–300 Hz), barras = ±2σ com piso de 5 % em |Z|.
# 2. Curvas: resposta (recursão de Wait) de cada modelo — inversão Occam do SimPEG, CNN 1D + física e ensemble profundo + física treinados no prior genérico, e inversão que parte da rede (rede como modelo inicial e de referência).
# 3. Linha de baixo: perfis de log10 ρ com profundidade linear até 5 km; faixa laranja = média do ensemble ± 2σ.
EX = ['GB03', 'GB05', 'GB09']; idx = [NOMES.index(n) for n in EX]
fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.6), gridspec_kw=dict(hspace=0.45, wspace=0.35, height_ratios=[1, 0.8, 1.3]))
ra_o, ph_o = rho_phase(ZR, f); era = 2*2*SGR/np.abs(ZR); eph = np.degrees(2*SGR/np.abs(ZR))
for j, (nm, i) in enumerate(zip(EX, idx)):
    a0, a1, a2 = axs[0, j], axs[1, j], axs[2, j]
    a0.errorbar(f, ra_o[i], yerr=[ra_o[i]*(1 - 1/(1 + era[i])), ra_o[i]*era[i]], fmt='o', ms=2.5, color=COL['obs'], lw=0.6, label='dado real')
    a1.errorbar(f, ph_o[i], yerr=eph[i], fmt='o', ms=2.5, color=COL['obs'], lw=0.6)
    for k in ('inversão padrão', 'CNN 1D + física', 'ensemble profundo + física', 'rede → inversão'):
        r, p = rho_phase(RESP[k][i], f); a0.plot(f, r, color=COL[k], lw=1.2, label=k); a1.plot(f, p, color=COL[k], lw=1.2)
        if k != 'ensemble profundo + física': a2.plot(stair(MODELOS[k][i]), zst, color=COL[k], lw=1.3)
    m, s = MODELOS['ensemble profundo + física'][i], S_ENS[i]
    a2.fill_betweenx(zst, stair(m - 2*s), stair(m + 2*s), color=COL['ensemble profundo + física'], alpha=0.18, lw=0, label='ensemble ± 2σ')
    a2.plot(stair(m), zst, color=COL['ensemble profundo + física'], lw=1.3)
    a0.set_xscale('log'); a0.set_yscale('log'); a1.set_xscale('log'); a1.set_ylim(0, 90)
    a0.set_title(f'{nm}: χ² inversão {CHI["inversão padrão"][i]:.1f}, rede {CHI["CNN 1D + física"][i]:.1f}', fontsize=8)
    a2.set_ylim(5, 0); a2.set_xlim(-0.5, 5.5); a2.set_xlabel('log₁₀ ρ (Ω·m)'); a1.set_xlabel('frequência (Hz)')
    if j == 0: a0.set_ylabel('ρa (Ω·m)'); a1.set_ylabel('fase (°)'); a2.set_ylabel('profundidade (km)')
for a, l in zip(axs[:, 0], 'abc'): panel_letter(a, l, dx=-0.32)
h, lab = axs[0, 0].get_legend_handles_labels(); fig.legend(h, lab, loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.savefig('real_curvas_ajuste.png'); print('fig1', {k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v}); plt.close(fig)
# ---------- Figura 2: PCA e χ² por estação ----------
# Methods: real_pca_chi2.png
# 1. (a) Dois primeiros componentes principais das 60 entradas (log10 ρa e fase/90) de 3000 curvas de treino do prior genérico na banda 0,01–300 Hz, e das nove estações reais; estações com escore > 1 (fora da distribuição pelo critério do notebook 05) em vermelho.
# 2. (b) χ² de cada estação para cada método, calculado com a recursão de Wait contra o dado real com σ de 5 % em |Z|; a linha tracejada marca χ² = 1 (ajuste dentro do ruído). Escala log no eixo do χ².
# 3. (c) Melhor χ² de modelos de 3, 5 e 8 camadas ajustados diretamente a cada estação (mínimos quadrados, 12 partidas aleatórias), comparado à inversão suave de 40 células.
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1, 1.5, 1.1], wspace=0.45))
ax = axs[0]; P = PCS_TR; ax.scatter(P[:, 0], P[:, 1], s=2, color='#c9ced6', rasterized=True, label='treino (prior genérico)')
fora = esc_real > 1; ax.scatter(PCS_R[~fora, 0], PCS_R[~fora, 1], s=18, color='#1D4E89', zorder=3, label='estação real')
ax.scatter(PCS_R[fora, 0], PCS_R[fora, 1], s=22, color='#B23A48', marker='D', zorder=3, label='estação fora (escore > 1)')
for i, nm in enumerate(NOMES):
    if fora[i]: ax.annotate(nm, PCS_R[i], textcoords='offset points', xytext=(5, 2), fontsize=7, color='#B23A48')
ax.set_xlabel('CP 1'); ax.set_ylabel('CP 2'); ax.set_title('Checagem PCA'); ax.set_ylim(-22, 12); ax.legend(loc='lower left', fontsize=6.5, markerscale=1.2, handletextpad=0.3, borderaxespad=0.1); panel_letter(ax, 'a')
ax = axs[1]; xs = np.arange(len(NOMES)); MK = [('CNN 1D', 'v', '#9aa5b1'), ('CNN 1D + física', 'o', COL['CNN 1D + física']), ('ensemble profundo + física', 's', COL['ensemble profundo + física']),
       ('CNN 1D + física (prior amplo)', '^', COL['CNN 1D + física (prior amplo)']), ('inversão padrão', 'D', '#444444'), ('rede → inversão', 'P', COL['rede → inversão'])]
CURTO = {'CNN 1D': 'CNN', 'CNN 1D + física': 'CNN + física', 'ensemble profundo + física': 'ensemble + física', 'CNN 1D + física (prior amplo)': 'CNN + física, prior amplo', 'inversão padrão': 'inversão', 'rede → inversão': 'rede → inversão'}
for k, mk, c in MK: ax.plot(xs, CHI[k], mk, color=c, ms=4.5, label=CURTO[k], lw=0)
ax.axhline(1, color='#666', ls='--', lw=0.8); ax.set_yscale('log'); ax.set_xticks(xs, [n[2:] for n in NOMES]); ax.set_xlabel('estação (GB)'); ax.set_ylabel('χ²')
ax.set_ylim(0.05, 300); ax.set_title('Ajuste do dado real'); ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.24), fontsize=6.5, ncol=3, handletextpad=0.1, columnspacing=0.6); panel_letter(ax, 'b')
ax = axs[2]
for n, mk, c in ((3, 'o', '#bfc6cf'), (5, 's', '#7d8a99'), (8, '^', '#3d4d5e')): ax.plot(xs, TL[f'{n} camadas'], mk, color=c, ms=4, label=f'{n} camadas', lw=0)
ax.plot(xs, TL['inversão suave (40 células)'], 'D', color='#444444', ms=4, mfc='none', label='inversão suave')
ax.axhline(1, color='#666', ls='--', lw=0.8); ax.set_yscale('log'); ax.set_xticks(xs, [n[2:] for n in NOMES]); ax.set_xlabel('estação (GB)'); ax.set_ylabel('χ²'); ax.set_ylim(0.05, 300)
ax.set_title('Modelos em camadas'); ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.24), fontsize=6.5, ncol=2, handletextpad=0.1, columnspacing=0.6); panel_letter(ax, 'c')
fig.savefig('real_pca_chi2.png'); print('fig2', {k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=6.5).items() if v}); plt.close(fig)
# ---------- Figura 3: seções 1D costuradas ao longo da linha ----------
# Methods: real_secao_georgina.png
# 1. Nove estações ao longo de 66 km (distância à GB01); cada coluna é o modelo 1D da estação, com largura até a metade da distância às vizinhas.
# 2. (a) inversão Occam padrão, (b) inversão que parte da CNN + física, (c) média do ensemble profundo + física, (d) σ do ensemble; profundidade linear até 5 km.
# 3. Acima de cada coluna, o χ² do modelo daquela linha (vermelho quando > 2).
d = np.array([DIST[n] for n in NOMES]); de = np.r_[d[0] - 3, (d[1:] + d[:-1])/2, d[-1] + 3]
fig, axs = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True, gridspec_kw=dict(hspace=0.42))
L = [('Inversão padrão', MODELOS['inversão padrão'], CHI['inversão padrão'], 'viridis', (0, 5)), ('Rede → inversão', MODELOS['rede → inversão'], CHI['rede → inversão'], 'viridis', (0, 5)),
     ('Ensemble profundo + física (média)', MODELOS['ensemble profundo + física'], CHI['ensemble profundo + física'], 'viridis', (0, 5)), ('Ensemble profundo + física (σ)', S_ENS, None, 'magma_r', (0, 1.2))]
for ax, (t, M, c, cm, (v0, v1)) in zip(axs, L):
    pm = ax.pcolormesh(de, zed/1000, np.clip(M, v0, v1).T, cmap=cm, vmin=v0, vmax=v1, shading='flat'); ax.set_ylim(5, 0); ax.set_ylabel('prof. (km)'); ax.set_title(t, fontsize=9, pad=13)
    cb = fig.colorbar(pm, ax=ax, pad=0.01, fraction=0.03); cb.set_label('σ (log₁₀ ρ)' if 'σ' in t else 'log₁₀ ρ (Ω·m)', fontsize=7)
    if c is not None:
        for x, ci in zip(d, c): ax.text(x, -0.12, f'χ² {ci:.1f}', ha='center', va='bottom', fontsize=7, color='#B23A48' if ci > 2 else '#333333', clip_on=False)
for a, l in zip(axs, 'abcd'): panel_letter(a, l, dx=-0.08)
axs[-1].set_xticks(d, [f'{nm}\n{x:.0f}' for nm, x in zip(NOMES, d)], fontsize=7)
axs[-1].set_xlabel('estação e distância ao longo da linha (km)')
fig.savefig('real_secao_georgina.png'); print('fig3', {k: v for k, v in render_check(fig, final_width_in=7.2, min_pt=7).items() if v}); plt.close(fig)
for fn in ('real_curvas_ajuste.png', 'real_pca_chi2.png', 'real_secao_georgina.png'): shutil.copy(fn, f'{B9}/{fn}')
