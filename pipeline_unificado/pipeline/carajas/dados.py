"""Etapa 01 · Dados: grade, rótulos (9 classes, OUTRAS fora), máscara de medida direta e distância aos contatos."""
import numpy as np
from scipy import ndimage

from .util import log, registrar, salvar_texto


def grade(cfg):
    z = np.load(cfg["caminhos"]["grade"] / "area_estudo.npz")
    G = dict(x0=float(z["x0"]), y0=float(z["y0"]), dx=float(z["celula"]), nx=int(z["nx"]), ny=int(z["ny"]),
             area=z["area"].astype(bool), crs=str(z["crs"]))
    G["x"] = G["x0"] + (np.arange(G["nx"]) + 0.5) * G["dx"]          # centros; linha 0 = sul (origin="lower")
    G["y"] = G["y0"] + (np.arange(G["ny"]) + 0.5) * G["dx"]
    G["extent"] = (G["x0"], G["x0"] + G["nx"] * G["dx"], G["y0"], G["y0"] + G["ny"] * G["dx"])
    return G


def rasterizar_geologia(cfg, G):
    """Rasteriza o shapefile (centro da célula dentro), mesma regra do E1. Devolve grade int8:
    0..8 = classes, 9 = OUTRAS, -1 = fora dos polígonos."""
    import geopandas as gpd
    from rasterio import features
    from rasterio.transform import from_origin
    gdf = gpd.read_file(cfg["caminhos"]["geologia"])
    classes = list(cfg["dados"]["classes"])
    cod = {c: k for k, c in enumerate(classes)}
    for k, c in enumerate(cfg["dados"]["ignorar"]):
        cod[c] = len(classes) + k
    desconhecidos = sorted(set(gdf[cfg["dados"]["campo_classe"]]) - set(cod))
    if desconhecidos:
        raise RuntimeError(f"grupos do shapefile fora da configuração: {desconhecidos}")
    shapes = [(geom, cod[g]) for geom, g in zip(gdf.geometry, gdf[cfg["dados"]["campo_classe"]])]
    tr = from_origin(G["x0"], G["y0"] + G["ny"] * G["dx"], G["dx"], G["dx"])
    r = features.rasterize(shapes, out_shape=(G["ny"], G["nx"]), transform=tr, fill=-1, dtype="int16", all_touched=False)
    return np.flipud(r).astype(np.int8)


def distancia_contatos_km(lito, G):
    """Distância (km) de cada célula ao contato geológico mais próximo (mudança de unidade entre vizinhas, OUTRAS incluída)."""
    ok = lito >= 0
    borda = np.zeros_like(ok)
    for eixo in (0, 1):
        a = np.diff(lito, axis=eixo) != 0
        a &= np.diff(ok.astype(np.int8), axis=eixo) == 0
        a &= (ok[:-1, :] if eixo == 0 else ok[:, :-1])
        if eixo == 0:
            borda[:-1, :] |= a
            borda[1:, :] |= a
        else:
            borda[:, :-1] |= a
            borda[:, 1:] |= a
    return (ndimage.distance_transform_edt(~borda) * G["dx"] / 1000).astype(np.float32)


def arquivo_atributos(cfg):
    nome = "atributos_tratados_125m.npz" if cfg["dados"]["usar_atributos_tratados"] else "atributos_125m.npz"
    return cfg["caminhos"]["grade"] / nome


def etapa01(cfg):
    G = grade(cfg)
    classes = list(cfg["dados"]["classes"])
    ncl = len(classes)
    rot_npz = np.load(cfg["caminhos"]["grade"] / "rotulos_125m.npz")["rotulos"]
    at = np.load(arquivo_atributos(cfg))
    medido = at["medido"].astype(bool)
    if cfg["dados"]["rasterizar_do_shapefile"]:
        lito = rasterizar_geologia(cfg, G)
        rot = np.where(lito < ncl, lito, -1).astype(np.int8)
        concord = float((rot == rot_npz)[G["area"]].mean())
    else:
        lito, rot, concord = rot_npz.copy(), rot_npz, float("nan")
    rot = np.where(G["area"], rot, -1).astype(np.int8)
    dist = distancia_contatos_km(lito, G)
    np.savez_compressed(cfg["caminhos"]["cache"] / "base.npz", rotulos=rot, lito=lito, medido=medido, dist_contato_km=dist)

    area = G["area"]
    n_area = int(area.sum())
    n_rot = int((rot >= 0).sum())
    n_med = int((medido & area).sum())
    n_outras = int(((lito >= ncl) & area).sum())
    R = ["ETAPA 01 · DADOS", f"Grade {G['dx']:g} m | {G['nx']} x {G['ny']} | CRS {G['crs']} | origem ({G['x0']:.0f}, {G['y0']:.0f})",
         f"Área de estudo (contorno de geologia_1M_recortada): {n_area:,} células = {n_area * G['dx']**2 / 1e6:,.0f} km²",
         f"Células com rótulo (9 classes): {n_rot:,} ({100 * n_rot / n_area:.1f}%) | OUTRAS (aluviões, Suíte Cateté; fora): {n_outras:,} ({100 * n_outras / n_area:.2f}%)",
         f"Concordância da rasterização refeita com rotulos_125m.npz (E1): {100 * concord:.3f}% das células da área",
         f"Cobertura: medida direta {n_med:,} ({100 * n_med / n_area:.1f}%) | interpolada {n_area - n_med:,} ({100 * (n_area - n_med) / n_area:.1f}%)",
         "", f"{'cod':>3} {'classe':20s} {'medidas':>10s} {'interpoladas':>13s} {'% medidas':>10s}"]
    linhas = [dict(etapa="01", metrica="celulas_area", valor=n_area), dict(etapa="01", metrica="celulas_rotuladas", valor=n_rot),
              dict(etapa="01", metrica="celulas_medidas", valor=n_med), dict(etapa="01", metrica="concordancia_rotulos_E1", valor=concord)]
    for k, c in enumerate(classes):
        m = int(((rot == k) & medido).sum())
        i = int(((rot == k) & ~medido).sum())
        R.append(f"{k:>3} {c:20s} {m:>10,} {i:>13,} {100 * m / max(m + i, 1):>9.1f}%")
        linhas += [dict(etapa="01", metrica="celulas_medidas", classe=c, valor=m), dict(etapa="01", metrica="celulas_interpoladas", classe=c, valor=i)]
    d = dist[(rot >= 0) & medido]
    R += ["", f"Células medidas e rotuladas a menos de {cfg['avaliacao']['distancia_contato_km']:g} km de um contato: "
              f"{100 * (d < cfg['avaliacao']['distancia_contato_km']).mean():.1f}%"]
    registrar(cfg, linhas, etapa="01")
    salvar_texto(cfg, "01_dados.txt", R)
    log("\n".join(R))
