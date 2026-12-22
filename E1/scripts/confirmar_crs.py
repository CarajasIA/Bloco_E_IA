#!/usr/bin/env python3
"""
Passo 2a - Confirma o CRS comparando X/Y do arquivo com LONGITUDE/LATITUDE.
Somente leitura. Dependência: numpy, pyproj
"""
from pathlib import Path

import numpy as np
from pyproj import Transformer

MAG = Path(__file__).resolve().parent.parent / "entradas" / "1125_MagLine.XYZ"
N_MAX = 100_000
CANDIDATOS = {
    "EPSG:32722": "WGS 84 / UTM 22S",
    "EPSG:31982": "SIRGAS 2000 / UTM 22S",
    "EPSG:32721": "WGS 84 / UTM 21S",
    "EPSG:31981": "SIRGAS 2000 / UTM 21S",
}

dados = []
with MAG.open("r", errors="replace") as f:
    for t in f:
        t = t.strip()
        if t and t[0] in "0123456789-+.":
            c = t.split(None, 9)
            try:
                dados.append((float(c[0]), float(c[1]),
                              float(c[7]), float(c[8])))
            except (ValueError, IndexError):
                continue
            if len(dados) >= N_MAX:
                break

x, y, lon, lat = np.array(dados).T
print(f"Registros usados: {len(x):,}")
print(f"Longitude: {lon.min():.4f} a {lon.max():.4f} | "
      f"Latitude: {lat.min():.4f} a {lat.max():.4f}")
print("\nDiferença entre o X/Y do arquivo e o X/Y calculado a partir de lon/lat:")

for epsg, nome in CANDIDATOS.items():
    tr = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    xx, yy = tr.transform(lon, lat)
    d = np.hypot(xx - x, yy - y)
    print(f"{epsg}  {nome:24s} mediana={np.median(d):14.3f} m   "
          f"máx={d.max():14.3f} m")