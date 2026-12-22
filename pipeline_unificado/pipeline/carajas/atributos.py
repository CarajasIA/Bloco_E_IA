"""Etapa 02 · Atributos: os 8 do E1 (valor da célula) + contexto (média e desvio em janelas 5/17/31/63)."""
import numpy as np
from scipy import ndimage

from .dados import arquivo_atributos, grade
from .util import log, registrar, salvar_texto


def grades_celula(cfg):
    """Dicionário nome -> grade float32 (log10 já aplicado onde configurado)."""
    at = np.load(arquivo_atributos(cfg))
    br = np.load(cfg["caminhos"]["grade"] / "bouguer_residual_125m.npz")
    out = {}
    for nome in cfg["atributos"]["celula"]:
        if nome == "BOUGRES":
            g = br[f"BOUGRES_s{int(cfg['atributos']['sigma_bouguer_residual_km'])}"].astype(np.float32)
        else:
            g = at[nome].astype(np.float32)
        if nome in cfg["atributos"]["log10"]:
            g = np.where(np.isfinite(g), np.log10(np.maximum(g, 1e-6)), np.nan).astype(np.float32)
        out[nome] = g
    if cfg["dados"].get("gama") == "asinh":
        out.update(gama_asinh(cfg, out))
    return out


def gama_asinh(cfg, gc):
    """Gama final (19/12, igual ao E2): desfaz o corte de extremos do E1, suaviza (gaussiana de 1 célula) e aplica
    asinh(x/s), com s = percentil 1 dos valores positivos nas células medidas e rotuladas. Sem piso e sem teto.
    flag 1 = só cortado pelo E1 -> volta o valor original; flag 3 = pico e extremo -> mediana da janela 5 x 5 sem o corte."""
    G = grade(cfg)
    base = np.load(cfg["caminhos"]["cache"] / "base.npz")
    valido = G["area"] & (base["rotulos"] >= 0) & base["medido"].astype(bool)
    for g in gc.values():
        valido &= np.isfinite(g)
    idx = np.flatnonzero(valido.ravel())
    T = np.load(cfg["caminhos"]["grade"] / "atributos_tratados_125m.npz")
    R0 = np.load(cfg["caminhos"]["grade"] / "atributos_125m.npz")
    out = {}
    for c in ("Kperc", "eU", "eTh"):
        f = T["flag_" + c]
        g0 = np.where(f == 1, R0[c].astype(np.float64), T[c].astype(np.float64))
        for i, j in zip(*np.where(f == 3)):
            w = g0[max(i - 2, 0):i + 3, max(j - 2, 0):j + 3].copy()
            w[min(i, 2), min(j, 2)] = np.nan
            g0[i, j] = np.nanmedian(w)
        rv = g0.ravel()[idx]
        esc = float(np.nanpercentile(rv[rv > 0], 1))
        ok = np.isfinite(g0)
        w = ndimage.gaussian_filter(ok.astype(float), 1.0)
        sv = np.where(ok, ndimage.gaussian_filter(np.where(ok, g0, 0), 1.0) / np.maximum(w, 1e-6), np.nan)
        out[c] = np.arcsinh(sv / esc).astype(np.float32)
        log(f"   gama asinh: {c} escala s = {esc:.4f}")
    return out


def nomes_colunas(cfg):
    n = [("log10(" + a + ")" if a in cfg["atributos"]["log10"] else a) for a in cfg["atributos"]["celula"]]
    for a in cfg["atributos"]["contexto"]:
        r = "log10(" + a + ")" if a in cfg["atributos"]["log10"] else a
        for j in cfg["atributos"]["janelas"]:
            n += [f"{r}_media{j}", f"{r}_desvio{j}"]
    return n


def grades_contexto(cfg, gc):
    """Lista de grades de contexto (mesma ordem de nomes_colunas). Ignora NaN, como no E1 (uniform_filter, mode='nearest')."""
    out = []
    for a in cfg["atributos"]["contexto"]:
        g = gc[a]
        ok = np.isfinite(g)
        g0 = np.where(ok, g, 0).astype(np.float32)
        okf = ok.astype(np.float32)
        for tam in cfg["atributos"]["janelas"]:
            n = np.maximum(ndimage.uniform_filter(okf, size=tam, mode="nearest"), 1e-6)
            m1 = ndimage.uniform_filter(g0, size=tam, mode="nearest") / n
            m2 = ndimage.uniform_filter(g0 ** 2, size=tam, mode="nearest") / n
            out += [m1.astype(np.float32), np.sqrt(np.maximum(m2 - m1 ** 2, 0)).astype(np.float32)]
    return out


def matriz(gc, gctx, cfg, idx):
    cols = [gc[a].ravel()[idx] for a in cfg["atributos"]["celula"]] + [g.ravel()[idx] for g in gctx]
    return np.column_stack(cols).astype(np.float32)


def buffer_km(cfg, G):
    return max(float(cfg["particao"]["buffer_min_km"]), max(cfg["atributos"]["janelas"]) * G["dx"] / 2000.0)


def etapa02(cfg):
    G = grade(cfg)
    base = np.load(cfg["caminhos"]["cache"] / "base.npz")
    rot, medido = base["rotulos"], base["medido"]
    gc = grades_celula(cfg)
    finito = np.ones_like(medido)
    for g in gc.values():
        finito &= np.isfinite(g)
    valido = G["area"] & (rot >= 0) & finito
    if not cfg["atributos"]["incluir_interpoladas"]:
        valido &= medido
    idx = np.flatnonzero(valido.ravel())
    log(f"calculando contexto ({len(cfg['atributos']['contexto'])} atributos x {len(cfg['atributos']['janelas'])} janelas)...")
    gctx = grades_contexto(cfg, gc)
    X = matriz(gc, gctx, cfg, idx)
    y = rot.ravel()[idx].astype(np.int8)
    nomes = nomes_colunas(cfg)
    np.savez(cfg["caminhos"]["cache"] / "amostras.npz", idx=idx, X=X, y=y, medido=medido.ravel()[idx],
             dist_contato_km=base["dist_contato_km"].ravel()[idx], nomes=np.array(nomes))
    n_med = int(medido.ravel()[idx].sum())
    R = ["ETAPA 02 · ATRIBUTOS", f"Atributos da célula ({len(cfg['atributos']['celula'])}): {', '.join(nomes[:len(cfg['atributos']['celula'])])}",
         f"Contexto: média e desvio de {', '.join(cfg['atributos']['contexto'])} em janelas {cfg['atributos']['janelas']} células "
         f"({len(gctx)} colunas) | total {X.shape[1]} colunas",
         f"Incluir células interpoladas: {cfg['atributos']['incluir_interpoladas']} | amostras: {len(idx):,} (medidas {n_med:,}, interpoladas {len(idx) - n_med:,})",
         f"Faixa de exclusão usada na partição: {buffer_km(cfg, G):.2f} km (= max({cfg['particao']['buffer_min_km']} km, raio da maior janela))"]
    registrar(cfg, [dict(etapa="02", metrica="n_amostras", valor=len(idx)), dict(etapa="02", metrica="n_colunas", valor=X.shape[1])], etapa="02")
    salvar_texto(cfg, "02_atributos.txt", R)
    log("\n".join(R))


def carregar_amostras(cfg):
    z = np.load(cfg["caminhos"]["cache"] / "amostras.npz")
    return {k: z[k] for k in z.files}
