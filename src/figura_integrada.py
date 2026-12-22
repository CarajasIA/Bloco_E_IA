"""E3 · Figura integrada do bloco E (tarefa 20) — ESQUELETO pronto para uso.

Depende de E1 (mapa litológico + incerteza) e E2 (domínios) ao longo de uma linha comum, na grade comum do bloco.
Monta uma figura com quatro faixas que dividem o mesmo eixo x (distância ao longo da linha):
    1. domínios de E2 (cor por domínio);
    2. unidade mais provável de E1 (cor por unidade) e a entropia da probabilidade (linha);
    3. seção de resistividade do E3 (rede), com a DOI;
    4. incerteza σ do E3 (ensemble profundo), com a DOI.

Como gerar a seção do E3 enquanto não há dado EM na área (limitação declarada no roteiro):
    secao_sintetica(unidades_e1, prior_por_unidade, prever) → sondagens sintéticas coerentes com a unidade
    de E1 em cada ponto, invertidas pela rede. Com dado real, troque por estações reais ao longo da linha.
"""
import numpy as np


def secao_sintetica(unidades_ao_longo, priors, prever, seed=0):
    """unidades_ao_longo: lista (n_x,) com o nome da unidade de E1 em cada ponto da linha.
    priors: dict unidade → objeto com sample(rng) → (rho, thk) (por exemplo, CarajasPrior restrito àquela unidade).
    prever: função F(N,60) → (média (N,40), σ (N,40)) — por exemplo, o ensemble profundo do notebook 04.
    Devolve dict com y_verdade, media, sigma, doi (n_x × 40 e n_x)."""
    from mtutil import MTSystem, forward_Z, add_noise, to_features, layered_to_grid, make_depth_grid, rho_phase, MU0
    S = MTSystem(); _, _, z_mid = make_depth_grid(); rng = np.random.default_rng(seed)
    Y, F, D = [], [], []
    for u in unidades_ao_longo:
        rho, thk = priors[u].sample(rng); Z = forward_Z(rho, thk, S); Zn, _ = add_noise(Z, S, rng)
        Y.append(layered_to_grid(rho, thk, z_mid)); F.append(to_features(Zn, S.freqs))
        ra, _ = rho_phase(Zn, S.freqs); D.append(np.sqrt(ra[0]/(2*np.pi*S.freqs[0]*MU0)))
    mu, sg = prever(np.array(F)); return dict(y_verdade=np.array(Y), media=mu, sigma=sg, doi=np.array(D))


def plot_secao_integrada(x_km, dominios_e2, unidades_e1, entropia_e1, secao, z_mid, z_max=5000.0, sigma_max=1.0, arquivo=None, titulo=None):
    """x_km (n_x,); dominios_e2 e unidades_e1: listas (n_x,) de rótulos; entropia_e1 (n_x,) em bits ou nats;
    secao: dict com 'media' e 'sigma' (n_x × 40, log10 ρ) e 'doi' (n_x, m). Devolve a figura (matplotlib)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    x = np.asarray(x_km, float); dx = np.diff(x).mean() if len(x) > 1 else 1.0; xe = np.r_[x - dx/2, x[-1] + dx/2]
    ze = np.zeros(len(z_mid) + 1)                               # bordas reais das células (z_mid = topo + espessura/2)
    for k in range(len(z_mid)): ze[k+1] = 2*z_mid[k] - ze[k]
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True, gridspec_kw={'height_ratios': [0.35, 0.55, 2, 2], 'hspace': 0.08})
    for a, rot, titulo_f in ((ax[0], dominios_e2, 'domínios (E2)'), (ax[1], unidades_e1, 'unidade mais provável (E1)')):
        nomes = list(dict.fromkeys(rot)); idx = np.array([nomes.index(r) for r in rot])
        cm = ListedColormap(plt.get_cmap('tab10').colors[:max(len(nomes), 1)])
        a.pcolormesh(xe, [0, 1], idx[None], cmap=cm, vmin=-0.5, vmax=len(nomes) - 0.5, shading='flat')
        a.set_yticks([]); a.set_ylabel(titulo_f, rotation=0, ha='right', va='center')
        ini = 0                                                  # um rótulo por trecho contínuo; trechos curtos ficam sem rótulo
        for j in range(1, len(idx) + 1):
            if j == len(idx) or idx[j] != idx[ini]:
                if (j - ini) >= 0.08*len(idx): a.text(x[ini:j].mean(), 0.5, nomes[idx[ini]], ha='center', va='center', fontsize=8, color='white')
                ini = j
    a2 = ax[1].twinx(); a2.plot(x, entropia_e1, color='k', lw=1.5); a2.set_ylabel('entropia (E1)', fontsize=8); a2.set_ylim(bottom=0)
    for a, campo, cmap, rot, vmax in ((ax[2], 'media', 'turbo_r', 'log₁₀ ρ (Ω·m)', None), (ax[3], 'sigma', 'magma_r', 'σ (log₁₀ ρ)', sigma_max)):
        pm = a.pcolormesh(xe, ze, np.asarray(secao[campo]).T, cmap=cmap, shading='flat', vmin=0 if vmax else None, vmax=vmax)
        a.plot(x, secao['doi'], 'w--', lw=1.5); a.set_ylim(z_max, 0); a.set_ylabel('profundidade (m)')   # profundidade em escala linear
        fig.colorbar(pm, ax=a, pad=0.01, label=rot, extend='max' if vmax else 'neither')
    ax[3].set_xlabel('distância ao longo da linha (km)')
    if titulo: fig.suptitle(titulo, x=0.02, ha='left')
    if arquivo: fig.savefig(arquivo, dpi=200, bbox_inches='tight')
    return fig
