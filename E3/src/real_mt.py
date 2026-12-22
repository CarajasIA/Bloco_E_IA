"""E3 · Dado MT real (tarefas 18–19) — ESQUELETO pronto para uso.

Depende de você: o arquivo EDI (formato padrão de MT) de uma estação real de banda larga.
Atenção (registrar no relatório):
  * o roteiro cita o AusAEM, que é TEM aerotransportado, não MT. Para o MT, um dado real equivalente seria
    um levantamento MT de banda larga (por exemplo, estações AusLAMP/AusMT da Geoscience Australia, ou dado
    do SGB). Confirmar com o professor;
  * as redes usam 30 frequências de 0,1 Hz a 10 kHz. Estações de período longo (por exemplo, AusLAMP, ≈ 1e-4–1 Hz)
    NÃO cobrem essa banda: a função `reamostrar` recusa a estação se faltar parte da banda.

Fluxo:
    est = ler_edi('estacao.edi')                       # freqs, Zxy, Zyx, variâncias (unidades de campo)
    Z, sig = impedancia_1d(est, modo='det')            # invariante 1D, em Ω (SI), convenção do forward
    Z30, sig30 = reamostrar(est['freqs'], Z, sig)      # para as 30 frequências do sistema
    res = processar_estacao(Z30, sig30, redes, pca=PCA_REF)   # previsão + σ + checagem de distribuição + inversão
"""
import re
import numpy as np

MU0 = 4e-7*np.pi*1.00000000055        # ≈ scipy.constants.mu_0 (SI-2019); usado só na conversão de unidades
CAMPO_PARA_SI = MU0*1e3               # Z [mV/km/nT] × μ0·1e3 = Z [Ω]  (E/H, com H em A/m)


def ler_edi(caminho):
    """Leitor mínimo de EDI (blocos >FREQ, >ZXXR … >ZYY.VAR). Devolve dict com freqs (Hz, crescente) e
    Zxx, Zxy, Zyx, Zyy (complexo, unidade de campo mV/km/nT) e as variâncias, quando houver."""
    txt = open(caminho, errors='replace').read()
    blocos = re.split(r'\n\s*>', '\n' + txt)
    def numeros(b):
        corpo = b.split('\n', 1)[1] if '\n' in b else ''
        return np.array([float(x) for x in re.findall(r'[-+]?\d*\.?\d+(?:[EeDd][-+]?\d+)?', corpo.replace('D', 'E').replace('d', 'e'))])
    d = {}
    for b in blocos:
        nome = b.split()[0].upper() if b.strip() else ''
        if nome in ('FREQ', 'ZXXR', 'ZXXI', 'ZXYR', 'ZXYI', 'ZYXR', 'ZYXI', 'ZYYR', 'ZYYI', 'ZXX.VAR', 'ZXY.VAR', 'ZYX.VAR', 'ZYY.VAR'):
            d[nome] = numeros(b)
    if 'FREQ' not in d or 'ZXYR' not in d:
        raise ValueError('EDI sem os blocos >FREQ e >ZXYR: confira o arquivo (pode ser um EDI de espectros, não de impedâncias)')
    o = np.argsort(d['FREQ']); out = {'freqs': d['FREQ'][o]}
    for c in ('XX', 'XY', 'YX', 'YY'):
        if f'Z{c}R' in d: out[f'z{c.lower()}'] = (d[f'Z{c}R'] + 1j*d[f'Z{c}I'])[o]
        if f'Z{c}.VAR' in d: out[f'z{c.lower()}_var'] = d[f'Z{c}.VAR'][o]
    return out


def impedancia_1d(est, modo='det', piso_rel=0.05):
    """Impedância 1D em Ω (SI), na convenção do forward dos notebooks (fase entre 0° e 90°).
    modo: 'det' = √(Zxx·Zyy − Zxy·Zyx) (invariante do determinante); 'xy'; 'yx' (usa −Zyx); 'media' = (Zxy − Zyx)/2.
    σ: desvio do |Z| a partir das variâncias do EDI, com piso relativo `piso_rel` (o mesmo nível de ruído do treino, 5 %)."""
    zxy, zyx = est['zxy'], est['zyx'] if 'zyx' in est else -est['zxy']
    if modo == 'det' and 'zxx' in est and 'zyy' in est:
        Z = np.sqrt(est['zxx']*est['zyy'] - zxy*zyx)
    elif modo == 'det':
        Z = np.sqrt(-zxy*zyx)
    elif modo == 'xy': Z = zxy
    elif modo == 'yx': Z = -zyx
    else: Z = 0.5*(zxy - zyx)
    Z = Z*CAMPO_PARA_SI
    Z = np.where(np.angle(Z) < 0, np.conj(Z), Z)          # leva a fase para 0–90° se a convenção de tempo for e^{−iωt}
    var = est.get('zxy_var', None)
    sig = np.sqrt(var)*CAMPO_PARA_SI if var is not None else np.zeros(len(Z))
    return Z, np.maximum(sig, piso_rel*np.abs(Z))


def reamostrar(freqs, Z, sig, freqs_alvo=None, tolerancia_dec=0.05):
    """Interpola log|Z|, fase e σ/|Z| em log f para as frequências do sistema (padrão: as 30 de MTSystem).
    Recusa (ValueError) se a estação não cobre a banda alvo: a rede não aceita frequências faltando."""
    if freqs_alvo is None:
        from mtutil import MTSystem; freqs_alvo = MTSystem().freqs
    lf, la = np.log10(freqs), np.log10(freqs_alvo)
    if la.min() < lf.min() - tolerancia_dec or la.max() > lf.max() + tolerancia_dec:
        raise ValueError(f'a estação cobre {freqs.min():.3g}–{freqs.max():.3g} Hz; a rede precisa de {freqs_alvo.min():.3g}–{freqs_alvo.max():.3g} Hz')
    amp = 10**np.interp(la, lf, np.log10(np.abs(Z))); fase = np.interp(la, lf, np.unwrap(np.angle(Z)))
    rel = np.interp(la, lf, sig/np.abs(Z))
    Z2 = amp*np.exp(1j*fase); return Z2, rel*amp


def processar_estacao(Z30, sig30, redes, pca=None, inverter=True):
    """Aplica todo o fluxo do E3 a uma estação já reamostrada.
    redes: dict nome → função F(N,60) → previsão. Uma entrada 'ensemble profundo' pode devolver (média, σ).
    pca: objeto de checagem de distribuição (ChecagemDistribuicao do notebook 05) — diz se a curva parece com o treino."""
    from mtutil import MTSystem, to_features
    S = MTSystem(); F = to_features(Z30[None], S.freqs); out = {'features': F[0]}
    if pca is not None: out['distribuicao'] = pca.avaliar(F)[0]
    for nome, f in redes.items():
        p = f(F); out[nome] = (p[0][0], p[1][0]) if isinstance(p, tuple) else p[0]
    if inverter:
        import e3inv
        r = e3inv.invert(Z30, sig30); r['doi'] = e3inv.doi_mt(r['sens'], Z30); out['inversão padrão'] = r
        if 'CNN 1D + física' in out:
            out['rede → m0 e mref'] = e3inv.invert(Z30, sig30, m0_log10=out['CNN 1D + física'], mref_log10=out['CNN 1D + física'])
    return out


def escrever_edi_sintetico(caminho, freqs, Z_si, rel=0.05, estacao='SINT01'):
    """Escreve um EDI mínimo a partir de uma impedância 1D sintética (Zxy = Z, Zyx = −Z, Zxx = Zyy = 0). Só para testes."""
    Zc = Z_si/CAMPO_PARA_SI; var = (rel*np.abs(Zc))**2
    fmt = lambda v: '\n'.join(' '.join(f'{x:.6e}' for x in v[i:i+5]) for i in range(0, len(v), 5))
    blocos = {'FREQ': freqs, 'ZXXR': 0*freqs, 'ZXXI': 0*freqs, 'ZXYR': Zc.real, 'ZXYI': Zc.imag, 'ZXY.VAR': var,
              'ZYXR': -Zc.real, 'ZYXI': -Zc.imag, 'ZYX.VAR': var, 'ZYYR': 0*freqs, 'ZYYI': 0*freqs}
    with open(caminho, 'w') as f:
        f.write(f'>HEAD\n  DATAID="{estacao}"\n>=MTSECT\n  NFREQ={len(freqs)}\n')
        for k, v in blocos.items(): f.write(f'>{k} //{len(v)}\n{fmt(np.asarray(v, float))}\n')
        f.write('>END\n')
