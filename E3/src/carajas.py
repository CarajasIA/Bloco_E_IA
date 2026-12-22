"""E3 · Família de modelos de Carajás (tarefa 17) — ESQUELETO pronto para uso.

Depende de E1 (Gabriel): a lista das unidades litológicas mais prováveis e a faixa de resistividade
de cada uma. Enquanto essa tabela não chega, `UNIDADES_EXEMPLO` serve só para testar o código:
os valores NÃO são de literatura conferida e NÃO devem ir para resultados.

Uso previsto, quando a tabela de E1 chegar (CSV):
    from carajas import ler_tabela_e1, CarajasPrior, gerar_conjuntos_carajas, ajustar_rede
    unid = ler_tabela_e1('unidades_E1.csv')
    prior = CarajasPrior(unid)
    DSc = gerar_conjuntos_carajas(prior, pasta='data_carajas')       # train/val/test com o mesmo sistema MT
    net2, hist = ajustar_rede(net, DSc, mu, sd, epochs=40)            # ajuste fino da CNN já treinada

Formato do CSV de E1 (uma linha por unidade):
    unidade,rho_min,rho_max,esp_min,esp_max,peso,papel
    Granito X,1000,20000,200,5000,0.3,embasamento
    ...
    rho em Ω·m; esp (espessura) em m; peso = frequência relativa da unidade na área (não precisa somar 1);
    papel ∈ {cobertura, intermediaria, embasamento}: define onde a unidade pode aparecer na coluna.
"""
from dataclasses import dataclass, field
import os
import numpy as np

# ---------------------------------------------------------------------------------------------
# PLACEHOLDER para testar o código. Substituir pela tabela de E1 + referências de literatura.
# ---------------------------------------------------------------------------------------------
UNIDADES_EXEMPLO = [
    dict(unidade='cobertura laterítica (EXEMPLO)', rho_min=30, rho_max=1000, esp_min=10, esp_max=80, peso=1.0, papel='cobertura'),
    dict(unidade='metavulcânica (EXEMPLO)', rho_min=100, rho_max=3000, esp_min=200, esp_max=3000, peso=0.4, papel='intermediaria'),
    dict(unidade='xisto grafitoso (EXEMPLO)', rho_min=1, rho_max=50, esp_min=30, esp_max=500, peso=0.2, papel='intermediaria'),
    dict(unidade='zona sulfetada (EXEMPLO)', rho_min=0.5, rho_max=20, esp_min=20, esp_max=300, peso=0.1, papel='intermediaria'),
    dict(unidade='granito/gnaisse (EXEMPLO)', rho_min=1000, rho_max=20000, esp_min=0, esp_max=0, peso=1.0, papel='embasamento'),
]


def ler_tabela_e1(caminho):
    """Lê o CSV de E1 e devolve a lista de dicionários no formato de UNIDADES_EXEMPLO (confere colunas e valores)."""
    import pandas as pd
    t = pd.read_csv(caminho)
    precisa = {'unidade', 'rho_min', 'rho_max', 'esp_min', 'esp_max', 'peso', 'papel'}
    falta = precisa - set(t.columns)
    if falta:
        raise ValueError(f'faltam colunas no CSV de E1: {sorted(falta)}')
    if (t.rho_min <= 0).any() or (t.rho_max < t.rho_min).any():
        raise ValueError('faixas de resistividade inválidas (rho_min > 0 e rho_max ≥ rho_min)')
    if not set(t.papel) <= {'cobertura', 'intermediaria', 'embasamento'}:
        raise ValueError('papel deve ser cobertura, intermediaria ou embasamento')
    if 'embasamento' not in set(t.papel):
        raise ValueError('é preciso ao menos uma unidade de embasamento (semi-espaço)')
    return t.to_dict('records')


@dataclass
class CarajasPrior:
    """Sorteia colunas geológicas de Carajás. Mesma interface de GenericLayeredPrior (método sample(rng) → rho, thk),
    então funciona direto com mtutil.make_dataset.

    Coluna = [cobertura (prob. p_cobertura)] + n_inter unidades intermediárias (sorteadas pelo peso) + embasamento.
    ρ de cada camada: log-uniforme na faixa da unidade. Espessura: log-uniforme na faixa da unidade.
    """
    unidades: list = field(default_factory=lambda: list(UNIDADES_EXEMPLO))
    n_inter: tuple = (1, 2, 3)
    p_cobertura: float = 0.8
    min_contraste: float = 1.5          # mesmo critério do prior genérico: camadas vizinhas diferem ≥ 1,5×

    def _por_papel(self, papel):
        u = [x for x in self.unidades if x['papel'] == papel]
        w = np.array([max(float(x['peso']), 0.0) for x in u]); return u, (w/w.sum() if w.sum() > 0 else None)

    def sample(self, rng, devolver_nomes=False):
        cob, wc = self._por_papel('cobertura'); inter, wi = self._por_papel('intermediaria'); emb, we = self._por_papel('embasamento')
        col = []
        if cob and rng.random() < self.p_cobertura: col.append(cob[rng.choice(len(cob), p=wc)])
        if inter:
            for _ in range(int(rng.choice(self.n_inter))): col.append(inter[rng.choice(len(inter), p=wi)])
        col.append(emb[rng.choice(len(emb), p=we)])
        rho, thk = [], []
        for k, u in enumerate(col):
            lo, hi = np.log10(u['rho_min']), np.log10(u['rho_max'])
            r = 10**rng.uniform(lo, hi)
            for _ in range(50):                                   # garante contraste com a camada de cima
                if not rho or max(r, rho[-1])/min(r, rho[-1]) >= self.min_contraste: break
                r = 10**rng.uniform(lo, hi)
            rho.append(r)
            if k < len(col) - 1: thk.append(10**rng.uniform(np.log10(max(u['esp_min'], 1.0)), np.log10(max(u['esp_max'], u['esp_min'], 1.0))))
        out = (np.array(rho), np.array(thk))
        return (*out, [u['unidade'] for u in col]) if devolver_nomes else out

    def fora_da_faixa_de_treino(self, faixa_treino=(1.0, 5000.0)):
        """Unidades cuja faixa de ρ sai da faixa do prior genérico de treino: a rede atual extrapola nelas (ver OOD ρ)."""
        return [u['unidade'] for u in self.unidades if u['rho_min'] < faixa_treino[0] or u['rho_max'] > faixa_treino[1]]


def gerar_conjuntos_carajas(prior, pasta='data_carajas', n=(6000, 750, 750), seed=100):
    """Gera train/val/test da família Carajás com o MESMO sistema MT e a mesma grade dos notebooks 01–05."""
    from mtutil import MTSystem, make_dataset
    os.makedirs(pasta, exist_ok=True); S = MTSystem(); out = {}
    for k, (nome, m) in enumerate(zip(('train', 'val', 'test'), n)):
        f = f'{pasta}/{nome}.npz'
        if not os.path.exists(f):
            np.savez_compressed(f, **make_dataset(m, prior, S, seed + k))
        out[nome] = dict(np.load(f))
    return out


def ajustar_rede(net, DSc, epochs=40, lr=5e-4, bs=128, seed=0, lam=0.0, sub=32, patience=8):
    """Ajuste fino (fine-tuning) de uma rede já treinada no prior genérico, usando a família Carajás.

    Mesmo laço dos notebooks 03/04: ruído novo a cada época, Adam, parada antecipada pelo RMSE de validação acima da DOI.
    lam > 0 acrescenta a perda física (forward de Wait), como na CNN + física. Devolve (rede, histórico).
    `net` é a classe Net dos notebooks (normalização embutida); a normalização do treino genérico é mantida.
    """
    import copy, torch
    from mtutil import MTSystem, add_noise, to_features, rho_phase, make_depth_grid, MU0
    from waitt import wait_torch
    S = MTSystem(); grid_thk, _, z_mid = make_depth_grid(); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = copy.deepcopy(net); opt = torch.optim.Adam(net.parameters(), lr=lr)
    tt = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Zv, sgv = add_noise(DSc['val']['Z'], S, np.random.default_rng(999)); Fv = tt(to_features(Zv, S.freqs)); Yv = DSc['val']['y']
    ra, _ = rho_phase(Zv, S.freqs); doi = np.sqrt(ra[:, 0]/(2*np.pi*S.freqs[0]*MU0)); Mv = z_mid[None] <= doi[:, None]; Mv[:, 0] = True
    ytr = tt(DSc['train']['y']); N = len(ytr); best, bad, state, hist = 1e9, 0, None, []
    for ep in range(epochs):
        Zn, _ = add_noise(DSc['train']['Z'], S, rng); F = tt(to_features(Zn, S.freqs)); SG = torch.tensor(S.rel_err()*np.abs(Zn))
        Zre, Zim = torch.tensor(Zn.real), torch.tensor(Zn.imag); perm = torch.randperm(N); net.train()
        for i in range(0, N, bs):
            b = perm[i:i+bs]; opt.zero_grad(); pred = net(F[b]); loss = ((pred - ytr[b])**2).mean()
            if lam > 0:
                k = min(sub, len(b)); Zp = wait_torch(pred[:k].clamp(-1, 5), grid_thk[:-1], S.freqs)
                rr, ri = (Zp.real - Zre[b][:k])/SG[b][:k], (Zp.imag - Zim[b][:k])/SG[b][:k]
                loss = loss + lam*(0.5*(torch.log1p(rr**2) + torch.log1p(ri**2))).mean().float()
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): pv = net(Fv).numpy()
        v = float(np.mean(np.sqrt(((pv - Yv)**2*Mv).sum(1)/Mv.sum(1)))); hist.append(v)
        if v < best - 1e-4: best, bad, state = v, 0, copy.deepcopy(net.state_dict())
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(state); return net.eval(), hist
