# ===== E3 · Notebook 09 (parte D): redes do prior ampliado no dado real + figuras =====
NORMA = pickle.load(open(f'{B9}/cache09/normalizacao_amplo.pkl', 'rb'))
def load_amplo(kind, seed):
    n = Net(CNN1D(n_out=80 if kind == 'nll_phys' else None), NORMA['MU'], NORMA['SD']); n.load_state_dict(torch.load(f'{B9}/cache09/amplo_{kind}_{seed}.pt', weights_only=False)['state']); return n.eval()
CNNa, PHYa, ENSa = load_amplo('mse', 0), load_amplo('phys', 0), [load_amplo('nll_phys', s) for s in range(5)]
def deep_ens_a(F):
    Q = np.stack([predict(n, F) for n in ENSa]); mu, var = Q[:, :, :40], np.exp(np.clip(Q[:, :, 40:], -9, 3)); return mu.mean(0), np.sqrt(mu.var(0) + var.mean(0))
def chi2b(Ylog, Z, sg):
    with torch.no_grad(): Zp = wait_torch(torch.as_tensor(np.atleast_2d(Ylog).astype(np.float64)).clamp(-1, 5.5), grid_thk[:-1], S9.freqs).numpy()
    return 0.5*(np.mean(((Z.real - Zp.real)/sg)**2, -1) + np.mean(((Z.imag - Zp.imag)/sg)**2, -1)), Zp
# checagem PCA no prior ampliado
DSa = {n: dict(np.load(f'{B9}/data_mt_banda_amplo/{n}.npz')) for n in ('train', 'val', 'test')}
CHKa = distribuicao.ChecagemDistribuicao(0.99).ajustar(noisy(DSa['train']['Z'], 5000)[0], noisy(DSa['val']['Z'], 999)[0])
esc_real_a = CHKa.escore(FR)
P_PHYa = predict(PHYa, FR); P_ENSa, S_ENSa = deep_ens_a(FR)
MODELOS.update({'CNN 1D (prior amplo)': predict(CNNa, FR), 'CNN 1D + física (prior amplo)': P_PHYa, 'ensemble profundo + física (prior amplo)': P_ENSa})
RNa = {nm: e3inv.invert(ZR[i], SGR[i], m0_log10=P_PHYa[i], mref_log10=P_PHYa[i], system=S9) for i, nm in enumerate(NOMES)}
MODELOS['rede (prior amplo) → inversão'] = np.stack([RNa[nm]['log10rho'] for nm in NOMES])
for k in ('CNN 1D (prior amplo)', 'CNN 1D + física (prior amplo)', 'ensemble profundo + física (prior amplo)', 'rede (prior amplo) → inversão'):
    CHI[k], RESP[k] = chi2b(MODELOS[k], ZR, SGR); TAB[k] = CHI[k]
for k in ('CNN 1D (prior amplo)', 'CNN 1D + física (prior amplo)', 'ensemble profundo + física (prior amplo)', 'rede (prior amplo) → inversão'): TAB[f'dif. p/ inversão: {k}'] = rms(MODELOS[k], P_INV)
TAB['escore PCA (prior amplo)'] = esc_real_a; TAB['iterações rede (prior amplo) → inversão'] = [RNa[nm]['iters'] for nm in NOMES]
TAB['tempo rede (prior amplo) → inversão (s)'] = [RNa[nm]['time_s'] for nm in NOMES]
TAB['σ ensemble amplo (0–5 km)'] = (S_ENSa*M5).sum(1)/M5.sum(1)
TAB['inversão dentro de ±2σ amplo (fração)'] = ((np.abs(P_INV - P_ENSa) <= 2*S_ENSa)*M5).sum(1)/M5.sum(1)
TAB.to_csv(f'{B9}/validacao_real_georgina.csv'); TAB.to_csv('validacao_real_georgina.csv')
ORD = ['semi-espaço', 'CNN 1D', 'CNN 1D + física', 'ensemble profundo + física', 'CNN 1D (prior amplo)', 'CNN 1D + física (prior amplo)', 'ensemble profundo + física (prior amplo)', 'inversão padrão', 'rede → inversão', 'rede (prior amplo) → inversão']
RES = pd.DataFrame({'χ² mediano': {k: float(np.median(CHI[k])) for k in ORD}, 'χ² ≤ 2 (de 9)': {k: int((CHI[k] <= 2).sum()) for k in ORD},
                    'dif. mediana p/ inversão (0–5 km)': {k: (float(np.median(rms(MODELOS[k], P_INV))) if k != 'inversão padrão' else 0.0) for k in ORD},
                    'iterações (mediana)': {'inversão padrão': float(np.median(TAB['iterações inversão'])), 'rede → inversão': float(np.median(TAB['iterações rede → inversão'])), 'rede (prior amplo) → inversão': float(np.median(TAB['iterações rede (prior amplo) → inversão']))}}).loc[ORD]
RES.to_csv(f'{B9}/resumo_real_georgina.csv'); RES.to_csv('resumo_real_georgina.csv')
print(f'PCA prior amplo: estações marcadas {int((esc_real_a > 1).sum())} de 9 | escores', np.round(esc_real_a, 2))
pd.set_option('display.width', 250); print(RES.round(3).to_string())
print(TAB[[c for c in TAB.columns if 'amplo' in c]].round(2).T.to_string())
pickle.dump(dict(MODELOS=MODELOS, S_ENS=S_ENS, S_ENSa=S_ENSa, CHI=CHI, RESP=RESP, DOI=DOI, DIST=DIST, POS=POS, NOMES=NOMES, esc_real=esc_real, esc_real_a=esc_real_a, ZR=ZR, SGR=SGR,
                 pcs_tr=CHK.componentes(Ftr[:3000])[:, :2], pcs_real=CHK.componentes(FR)[:, :2]), open(f'{B9}/cache09/parteD.pkl', 'wb'))
