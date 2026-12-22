"""Extensão espacial dos levantamentos brutos 1123 (gravimetria + mag) e 1125 (gama + mag) e comparação
com a área de estudo (interseção) e com o mapa geológico 1:1M do Pará.

Entrada: arquivos de pontos X Y amostrados (1 de cada 10 pontos das linhas de voo), gerados por
    unzip -p programa_v8.zip entradas/1125_GamaLine.XYZ | awk 'substr($0,1,1)==" " {n++; if(n%10==0) print $1, $2}'
(idem para 1123_GravLine), o polígono da interseção e o geojson para_1M_recorte (ambos em programa_v8.zip).
Uso: python extensao_levantamentos.py xy_1125.txt xy_1123.txt poligono.shp para_1M.geojson geologia_1M_recortada.shp saida_dir
"""
import sys
from pathlib import Path

import numpy as np
import geopandas as gpd
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import unary_union

CEL = 2000.0   # m


def footprint(xy, x0, y1, nx, ny, fechar=3):
    i = ((xy[:, 0] - x0) // CEL).astype(int)
    j = ((y1 - xy[:, 1]) // CEL).astype(int)
    ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
    m = np.zeros((ny, nx), bool)
    m[j[ok], i[ok]] = True
    m = ndimage.binary_closing(m, iterations=fechar)
    return ndimage.binary_fill_holes(m)


def main(a1125, a1123, poly, para, geo, saida):
    saida = Path(saida)
    xa, xb = np.loadtxt(a1125), np.loadtxt(a1123)
    xmin = min(xa[:, 0].min(), xb[:, 0].min()) - 10e3
    xmax = max(xa[:, 0].max(), xb[:, 0].max()) + 10e3
    ymin = min(xa[:, 1].min(), xb[:, 1].min()) - 10e3
    ymax = max(xa[:, 1].max(), xb[:, 1].max()) + 10e3
    nx, ny = int((xmax - xmin) // CEL) + 1, int((ymax - ymin) // CEL) + 1
    tr = from_origin(xmin, ymax, CEL, CEL)
    fa, fb = footprint(xa, xmin, ymax, nx, ny), footprint(xb, xmin, ymax, nx, ny)
    P = gpd.read_file(poly)
    pm = features.rasterize([(g, 1) for g in P.geometry], out_shape=(ny, nx), transform=tr, fill=0).astype(bool)
    G = gpd.read_file(para)
    try:
        G = G.to_crs(P.crs)
        gm = features.rasterize([(g, 1) for g in G.geometry if g is not None], out_shape=(ny, nx), transform=tr, fill=0).astype(bool)
        geo_ok = True
    except Exception as e:  # noqa: BLE001
        print("aviso: reprojeção do mapa 1:1M falhou:", e)
        gm, geo_ok = np.zeros_like(fa), False
    km2 = CEL * CEL / 1e6
    A = lambda m: float(m.sum() * km2)
    fora = fa & ~pm
    so_gama = fa & ~fb
    fora_com_grav = fora & fb
    res = {
        "1125 (gama+mag) – área do levantamento": A(fa),
        "1123 (grav+mag) – área do levantamento": A(fb),
        "interseção 1125 ∩ 1123": A(fa & fb),
        "polígono da área de estudo (rasterizado a 2 km)": A(pm),
        "1125 fora do polígono de estudo": A(fora),
        "  dos quais sem gravimetria 1123 (só gama + mag)": A(fora & ~fb),
        "  dos quais com gravimetria 1123 (fora do contorno do mapa recortado)": A(fora_com_grav),
        "1123 fora do polígono de estudo": A(fb & ~pm),
        "1123 fora do polígono e coberto pelo mapa 1:1M do Pará": A(fb & ~pm & gm) if geo_ok else float("nan"),
        "1125 fora do polígono e coberto pelo mapa 1:1M do Pará": A(fora & gm) if geo_ok else float("nan"),
        "1125 fora do polígono, com gravimetria E coberto pelo 1:1M": A(fora_com_grav & gm) if geo_ok else float("nan"),
    }
    for k, v in res.items():
        print(f"{k:75s} {v:12,.0f} km²")
    # componentes conexas da área externa com os três dados (candidatas a teste externo)
    lab, n = ndimage.label(fora_com_grav & (gm if geo_ok else True))
    tam = np.bincount(lab.ravel())[1:] * km2 if n else np.array([])
    # figura
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ext = (xmin / 1e3, (xmin + nx * CEL) / 1e3, (ymax - ny * CEL) / 1e3, ymax / 1e3)
    fig, ax = plt.subplots(figsize=(8, 9))
    if geo_ok:
        ax.imshow(np.ma.masked_where(~gm, gm), extent=ext, cmap=matplotlib.colors.ListedColormap(["#DDDDDD"]), alpha=0.8)
    from shapely import affinity
    for g in P.geometry:
        gg = affinity.scale(g.boundary, 1e-3, 1e-3, origin=(0, 0))
        gpd.GeoSeries([gg]).plot(ax=ax, color="k", lw=1.0)
    ax.plot([], [], color="k", label="Study area (intersection polygon)")
    for m, cor, rot in ((fa, "#0072B2", "Survey 1125 (gamma + mag)"), (fb, "#D55E00", "Survey 1123 (gravity + mag)")):
        ax.contour(m.astype(float), levels=[0.5], colors=[cor], extent=ext, origin="upper", linewidths=1.8)
        ax.plot([], [], color=cor, label=rot)
    if geo_ok:
        ax.fill_between([], [], color="#DDDDDD", label="1:1M geological map (Pará)")
    ax.imshow(np.ma.masked_where(~(fora_com_grav & gm), np.ones_like(gm)), extent=ext, cmap=matplotlib.colors.ListedColormap(["#009E73"]), alpha=0.6)
    ax.fill_between([], [], color="#009E73", alpha=0.6, label="All 3 data + map, outside study area")
    ax.set_xlabel("Easting (km, UTM 22S, SIRGAS 2000)")
    ax.set_ylabel("Northing (km)")
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=8)
    x0b, y0b = ext[1] - 80, ext[2] + 15
    ax.plot([x0b, x0b + 50], [y0b, y0b], "k-", lw=3)
    ax.text(x0b + 25, y0b + 3, "50 km", ha="center", fontsize=8)
    ax.set_title("Footprint of raw airborne surveys vs. study area")
    fig.savefig(saida / "extensao_levantamentos.png", dpi=150, bbox_inches="tight")
    return res, tam


if __name__ == "__main__":
    res, tam = main(*sys.argv[1:7])
    print("componentes externas com os 3 dados + mapa (km²):", np.sort(tam)[::-1][:10].round(0).tolist())
