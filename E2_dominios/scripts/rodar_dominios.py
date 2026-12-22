# ──────────────────────────────────────────────────────────────────────
# rodar_dominios.py · RODA UM MÉTODO EM VÁRIAS SEMENTES (RETOMÁVEL)
# PROPÓSITO : Roda K-means, GMM, SOM, autoencoder ou UMAP sobre resultados/atributos_log.npz e grava
#             um arquivo por semente em resultados/rotulos/<método>/s<semente>.npz.
# FINALIDADE: As rodadas mais longas (GMM com 50 inícios e UMAP) levam de 10 a 35 min. Rodando pelo
#             terminal, dá para deixar em segundo plano, rodar métodos em paralelo e, se cair, retomar
#             de onde parou (semente já gravada é pulada).
# AÇÃO      : Rodar o notebook 01 antes (ele grava os atributos). Depois, da pasta do repositório:
#               python scripts/rodar_dominios.py km
#               python scripts/rodar_dominios.py gmm 0,1,2,...,49
#             ou tudo de uma vez:  bash scripts/rodar_tudo.sh
# ──────────────────────────────────────────────────────────────────────
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2carajas import config as cfg          # noqa: E402
from e2carajas import metodos                # noqa: E402

met = sys.argv[1]
if met not in metodos.METODOS:
    sys.exit(f"método '{met}' desconhecido; use um de {list(metodos.METODOS)}")
if len(sys.argv) > 2:
    sementes = [int(s) for s in sys.argv[2].split(",")]
elif met == "gmm":
    sementes = list(range(cfg.GMM_INICIOS_POR_RODADA * cfg.GMM_RODADAS))    # 0..49
else:
    sementes = list(cfg.SEMENTES)

if not cfg.ARQ_ATRIBUTOS.exists():
    sys.exit(f"Não achei {cfg.ARQ_ATRIBUTOS}. Rode o notebook 01 antes.")
F = np.load(cfg.ARQ_ATRIBUTOS)
X = F["X23"]
n = len(X)
sub, metade = metodos.amostras_fixas(n)
pasta = cfg.PASTA_ROTULOS / met
pasta.mkdir(parents=True, exist_ok=True)

for sd in sementes:
    arq = pasta / f"s{sd}.npz"
    if arq.exists():
        continue                                   # já rodou: retoma do ponto onde parou
    t0 = time.time()
    extra = {}
    if met == "km":
        lb = metodos.kmeans(X, sd, sub)
    elif met == "gmm":
        lb, logL = metodos.gmm(X, sd)
        extra = dict(logL=logL)
    elif met == "som":
        lb = metodos.som(X, sd, metade)
    elif met == "ae":
        lb = metodos.autoencoder(X, sd, metade, sub)
    elif met == "umap":
        lb = metodos.umap_dominios(F["X48"], sd)
    tmp = str(arq) + ".tmp.npz"                    # grava num temporário e renomeia: nunca fica arquivo pela metade
    np.savez_compressed(tmp, lb=np.asarray(lb).astype(np.int8), t=time.time() - t0, **extra)
    os.replace(tmp, arq)
    print(f"{met} semente {sd}: {time.time() - t0:.0f} s", flush=True)
print("fim", met, flush=True)
