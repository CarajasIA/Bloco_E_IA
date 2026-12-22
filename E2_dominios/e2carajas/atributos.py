# ──────────────────────────────────────────────────────────────────────
# atributos.py · MONTAGEM DOS ATRIBUTOS DO E2
# PROPÓSITO : Monta as duas matrizes de atributos da versão final do E2:
#             X23 (K-means, GMM, SOM e autoencoder) e X48 (UMAP), com o gama sem o corte de extremos, suavizado (125 m) e em asinh.
# FINALIDADE: Deixar a montagem dos atributos num único lugar, igual para todos os métodos.
# AÇÃO      : O notebook 01 chama monta_atributos() e grava resultados/atributos_asinh.npz.
# ──────────────────────────────────────────────────────────────────────
import numpy as np
from scipy import ndimage as ndi

from . import config as cfg


def suaviza(g, sigma=1.0):
    """Filtro gaussiano que ignora NaN (não 'puxa' o vazio para dentro do dado).
    Divide a média ponderada pelos pesos das células válidas; a célula vazia continua vazia."""
    ok = np.isfinite(g)
    g0 = np.where(ok, g, 0)
    w = ndi.gaussian_filter(ok.astype(float), sigma)
    return np.where(ok, ndi.gaussian_filter(g0, sigma) / np.maximum(w, 1e-6), np.nan)


def media_desvio(g, janela, dtype=np.float64):
    """Média e desvio-padrão numa janela quadrada (janela × janela células), ignorando NaN.
    É o 'contexto' do E1: a média diz o nível do entorno e o desvio diz se o entorno é homogêneo ou misturado."""
    ok = np.isfinite(g)
    g0 = np.where(ok, g, 0).astype(dtype)
    n = np.maximum(ndi.uniform_filter(ok.astype(dtype), janela, mode="nearest"), 1e-6)
    m1 = ndi.uniform_filter(g0, janela, mode="nearest") / n
    m2 = ndi.uniform_filter(g0 ** 2, janela, mode="nearest") / n
    return m1, np.sqrt(np.maximum(m2 - m1 ** 2, 0))


def nome_coluna(a):
    return f"log10({a})" if a in cfg.ATRIB_LOG10 else a


def colunas_e1(gc, idx):
    """Os 48 atributos do E1: 8 da célula + média e desvio de 5 atributos em 4 janelas (5·4·2 = 40).
    (Mesma conta do pipeline unificado; o contexto é feito em float32 como lá, para dar os mesmos números.)"""
    nomes = [nome_coluna(a) for a in cfg.ATRIB_CELULA]
    cols = [gc[a].ravel()[idx] for a in cfg.ATRIB_CELULA]
    for a in cfg.ATRIB_CONTEXTO:
        for t in cfg.JANELAS:
            m, d = media_desvio(gc[a], t, dtype=np.float32)
            cols += [m.astype(np.float32).ravel()[idx], d.astype(np.float32).ravel()[idx]]
            nomes += [f"{nome_coluna(a)}_media{t}", f"{nome_coluna(a)}_desvio{t}"]
    return np.column_stack(cols).astype(np.float32), nomes


def gama_log(gc):
    """VERSÃO ANTERIOR (não usada; fica para comparação). K, eU e eTh suavizados (gaussiana de 1 célula) e depois em log natural.

    Por que log e não clr: o clr tira o nível total de radioelementos e deixa só as proporções, mas aqui o
    nível total é o que mais separa as rochas (os granitos são altos nos três canais). O log mantém o nível
    e ainda comprime a cauda. Por que suavizar: depois do tratamento de picos sobra ruído de contagem,
    que nas 10% de células mais ruidosas chega a 34% do valor no K e 23% no eU. Uma gaussiana de 125 m
    tira esse ruído sem apagar feições, porque as linhas de voo estão a 500 m (4 células).
    Piso do log: valores ≤ 0 (eU tem 2,1% das células medidas ≤ 0, já no dado original) não têm log;
    eles vão para o percentil 1 do canal. Por isso aparece um domínio pequeno de 'eU muito baixo'."""
    LG = {}
    for c in cfg.GAMA:
        g = suaviza(gc[c].astype(np.float64), cfg.SIGMA_SUAVIZACAO_GAMA)
        piso = max(np.nanpercentile(g, cfg.PERCENTIL_PISO_LOG), 1e-3)
        LG[c] = np.log(np.maximum(g, piso))
    return LG


def gama_asinh(gc, idx):
    """Versão final do gama: corte de extremos do E1 desfeito, suavização gaussiana de 1 célula e asinh(x/s).

    Corte desfeito: o E1 limita os extremos em mediana ± 6 × MAD (eU 9,82 ppm, eTh 45,1 ppm), e 75–85% das
    células cortadas são Granitos tipo A, então o corte achata rocha, não ruído. Onde o E1 só cortou
    (flag 1) volta o valor original; onde era pico e extremo (flag 3) entra a mediana da janela 5 × 5 sem o corte.
    asinh em vez de log: asinh(x/s) ≈ ln(2x/s) nos valores altos e é quase linear perto de zero, então aceita
    os valores ≤ 0 do eU (2,1% das células medidas, ruído de contagem) sem piso. O piso do log criava um
    domínio artificial de 'eU no piso'. Escala s = percentil 1 dos valores positivos medidos de cada canal
    (K 0,034 %, eU 0,12 ppm, eTh 1,32 ppm)."""
    from .dados import le_npz
    bruto = le_npz(cfg.ARQ_GRADE_BRUTA)
    trat = le_npz("atributos_tratados_125m.npz")
    LG = {}
    for c in cfg.GAMA:
        raw = bruto[c].astype(np.float64)
        f = trat["flag_" + c]
        g0 = np.where(f == 1, raw, gc[c].astype(np.float64))
        for i, j in zip(*np.where(f == 3)):
            w = g0[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].copy()
            w[min(i, 2), min(j, 2)] = np.nan
            g0[i, j] = np.nanmedian(w)
        rv = g0.ravel()[idx]
        s = float(np.nanpercentile(rv[rv > 0], cfg.PERCENTIL_ESCALA_ASINH))
        LG[c] = np.arcsinh(suaviza(g0, cfg.SIGMA_SUAVIZACAO_GAMA) / s)
    return LG


def colunas_gama_log(LG, idx, janelas):
    out = {}
    for c in cfg.GAMA:
        out["log" + c] = LG[c].ravel()[idx]
        for t in janelas:
            m, d = media_desvio(LG[c], t)
            out[f"log{c}_media{t}"] = m.ravel()[idx]
            out[f"log{c}_desvio{t}"] = d.ravel()[idx]
    return out


def zscore(X, semente=0):
    """Padronização z (média 0, desvio 1) com média e desvio de uma amostra de 200 mil células.
    NaN (raro) vira a mediana da coluna. Testei escala robusta (mediana e IQR) e deu praticamente o mesmo."""
    X = np.where(np.isfinite(X), X, np.nanmedian(X, 0))
    sub = np.random.default_rng(semente).choice(len(X), cfg.N_AMOSTRA_PADRONIZACAO, replace=False)
    return ((X - X[sub].mean(0)) / X[sub].std(0)).astype(np.float32)


def monta_atributos(gc, idx):
    """Devolve X23, X48 (já padronizados), os nomes das colunas e a matriz dos 48 do E1 (sem padronizar)."""
    X48_e1, nomes_e1 = colunas_e1(gc, idx)
    LG = gama_asinh(gc, idx)
    # Conjunto principal (23): gama em log (valor da célula + média e desvio em 31 e 63 células),
    # log10 do sinal analítico (célula + janelas 31 e 63), Bouguer, gradiente da Bouguer e Bouguer residual.
    # Ficam de fora (varredura de 24 conjuntos com K-means no E2): as janelas de 5 e 17 células, que quase repetem
    # o valor da célula, e o campo magnético com as janelas dele (tirá-lo deu o melhor posto médio em 8 métricas).
    # O K tinha saído na versão com gama cru (ruidoso e muito correlacionado com eU e eTh); em log ele volta.
    A = colunas_gama_log(LG, idx, cfg.JANELAS_CONJUNTO_23)
    fixos = [n for n in nomes_e1 if n in ("log10(ASA)", "BOUG", "GBOUG", "BOUGRES")
             or (n.startswith("log10(ASA)_") and (n.endswith("31") or n.endswith("63")))]
    N23 = list(A) + fixos
    X23 = np.column_stack([A[n] for n in A] + [X48_e1[:, nomes_e1.index(n)] for n in fixos])
    # Conjunto do UMAP (48): os mesmos 48 do E1, trocando as 15 colunas de gama cru pelas 27 de gama em log
    # (célula + 4 janelas). O UMAP aguenta mais colunas porque trabalha com vizinhança, não com covariância.
    B = colunas_gama_log(LG, idx, cfg.JANELAS)
    resto = [n for n in nomes_e1 if n.split("_")[0] not in cfg.GAMA]
    N48 = list(B) + resto
    X48 = np.column_stack([B[n] for n in B] + [X48_e1[:, nomes_e1.index(n)] for n in resto])
    return dict(X23=zscore(X23), X48=zscore(X48), N23=np.array(N23), N48=np.array(N48),
                X48_e1=X48_e1, nomes_e1=np.array(nomes_e1))
