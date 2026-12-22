"""Etapa 07 · Mapa: probabilidades fora do fold (OOF) para toda a área, entropia e mapa de
discordância confiante (previsto ≠ rótulo com entropia baixa). GeoTIFF + PNG."""
import numpy as np

from .atributos import buffer_km, carregar_amostras, grades_celula, grades_contexto, matriz
from .dados import grade
from .modelos import amostra_treino, treinar
from .particao import carregar_folds, treino_teste
from .util import log, registrar, salvar_texto


def gravar_geotiff(arq, bandas, G, cfg, nodata):
    import rasterio
    from rasterio.transform import from_origin
    prj = cfg["caminhos"]["geologia"].with_suffix(".prj").read_text()
    tr = from_origin(G["x0"], G["y0"] + G["ny"] * G["dx"], G["dx"], G["dx"])
    with rasterio.open(arq, "w", driver="GTiff", height=G["ny"], width=G["nx"], count=len(bandas), dtype=bandas[0].dtype,
                       crs=rasterio.crs.CRS.from_wkt(prj), transform=tr, nodata=nodata, compress="deflate") as ds:
        for i, b in enumerate(bandas, 1):
            ds.write(np.flipud(b), i)                 # grade interna: linha 0 = sul; GeoTIFF: linha 0 = norte


def etapa07(cfg, nome=None, bloco_km=None):
    nome = nome or cfg["mapa"]["modelo"]
    b = bloco_km or cfg["mapa"]["bloco_km"]
    G = grade(cfg)
    A = carregar_amostras(cfg)
    X, y = A["X"], A["y"].astype(np.int64)
    ncl = len(cfg["dados"]["classes"])
    buf = buffer_km(cfg, G)
    k = int(cfg["particao"]["k_folds"])
    fg, fa = carregar_folds(cfg, b)
    dist_am = np.load(cfg["caminhos"]["cache"] / f"folds_{int(b)}km.npz")["dist_amostra_km"]
    log("atributos de toda a área...")
    gc = grades_celula(cfg)
    fin = G["area"].copy()
    for g in gc.values():
        fin &= np.isfinite(g)
    gctx = grades_contexto(cfg, gc)
    proba = np.full((G["ny"] * G["nx"], ncl), np.nan, dtype=np.float32)
    for f in range(k):
        tr, _ = treino_teste(fa, dist_am, f, buf)
        itr = amostra_treino(cfg, tr, b, f)              # mesma amostra da etapa 04
        alvo = np.flatnonzero((fin & (fg == f)).ravel())
        prever = treinar(nome, cfg, X[itr], y[itr], ncl)
        for ini in range(0, len(alvo), 500_000):
            parte = alvo[ini:ini + 500_000]
            proba[parte] = prever(matriz(gc, gctx, cfg, parte))
        log(f"   fold {f}: {len(alvo):,} células previstas")
    del gctx
    ok = np.isfinite(proba[:, 0])
    pred = np.full(len(ok), -1, dtype=np.int16)
    pred[ok] = proba[ok].argmax(1)
    pmax = np.full(len(ok), np.nan, dtype=np.float32)
    pmax[ok] = proba[ok].max(1)
    H = np.full(len(ok), np.nan, dtype=np.float32)
    pp = np.clip(proba[ok], 1e-9, 1)
    H[ok] = -(pp * np.log(pp)).sum(1) / np.log(ncl)       # entropia normalizada 0–1
    base = np.load(cfg["caminhos"]["cache"] / "base.npz")
    rot, medido = base["rotulos"].ravel(), base["medido"].ravel()
    thr = float(cfg["mapa"]["entropia_baixa"])
    disc = np.full(len(ok), -1, dtype=np.int16)          # -1 sem dado; 0 concorda; 1 discorda incerto; 2 discorda confiante
    m = ok & (rot >= 0)
    disc[m] = 0
    disc[m & (pred != rot)] = 1
    disc[m & (pred != rot) & (H < thr)] = 2
    sh = (G["ny"], G["nx"])
    out = cfg["caminhos"]["resultados"]
    gravar_geotiff(out / f"07_mapa_{nome}_{int(b)}km.tif", [pred.reshape(sh), disc.reshape(sh)], G, cfg, -1)
    gravar_geotiff(out / f"07_incerteza_{nome}_{int(b)}km.tif", [pmax.reshape(sh), H.reshape(sh)], G, cfg, np.nan)
    np.savez_compressed(cfg["caminhos"]["cache"] / f"mapa_{nome}_{int(b)}km.npz", pred=pred.reshape(sh), pmax=pmax.reshape(sh),
                        entropia=H.reshape(sh), discordancia=disc.reshape(sh))
    n_lab = int(m.sum())
    n_conf = int((disc == 2).sum())
    n_conf_med = int(((disc == 2) & medido).sum())
    acc = float((pred[m] == rot[m]).mean())
    R = [f"ETAPA 07 · MAPA OOF ({nome}, blocos {b} km)", f"Células previstas (toda a área, medidas e interpoladas): {int(ok.sum()):,}",
         f"Células rotuladas previstas: {n_lab:,} | concordância com o mapa 1:1M: {100 * acc:.1f}%",
         f"Discordância confiante (previsto ≠ rótulo e entropia normalizada < {thr}): {n_conf:,} células ({100 * n_conf / n_lab:.1f}% das rotuladas; "
         f"{n_conf_med:,} em células com medida direta)",
         f"Entropia normalizada média: {np.nanmean(H):.3f}", "",
         "Arquivos: 07_mapa_*.tif (banda 1 = classe prevista 0–8, banda 2 = discordância: 0 concorda, 1 discorda incerto, 2 discorda confiante) e",
         "07_incerteza_*.tif (banda 1 = probabilidade máxima, banda 2 = entropia normalizada). CRS EPSG:31982 (SIRGAS 2000 / UTM 22S).",
         "Atenção: as probabilidades vêm de um modelo com pesos de classe balanceados e não calibrado; use-as para ordenar a confiança."]
    registrar(cfg, [dict(etapa="07", modelo=nome, bloco_km=b, metrica="concordancia_mapa", valor=acc),
                    dict(etapa="07", modelo=nome, bloco_km=b, metrica="frac_discordancia_confiante", valor=n_conf / n_lab),
                    dict(etapa="07", modelo=nome, bloco_km=b, metrica="entropia_media", valor=float(np.nanmean(H)))], etapa="07", modelo=nome, bloco_km=b)
    salvar_texto(cfg, "07_mapa.txt", R)
    log("\n".join(R))
