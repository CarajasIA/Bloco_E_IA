# ──────────────────────────────────────────────────────────────────────
# figuras.py · MAPAS E LEGENDAS
# PROPÓSITO : Funções de desenho usadas no notebook 03 (mapas de classes, de domínios e de valores contínuos).
# FINALIDADE: Deixar as células do notebook curtas e todos os mapas com o mesmo visual.
# AÇÃO      : Só define funções.
# ──────────────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage as ndi

from . import config as cfg


class Mapeador:
    """Leva um valor por célula medida para uma imagem do mapa inteiro.

    As células medidas ficam só nas linhas de voo (1 a cada 4 linhas da grade). Para o mapa ficar legível, cada
    célula vazia recebe o valor da célula medida mais próxima, até 8 células (1 km); mais longe fica em branco.
    Isso é SÓ para desenhar: todas as métricas usam apenas as células medidas.
    O mapa é desenhado a cada 4 células (500 m) para a figura não ficar pesada."""

    def __init__(self, G, idx, passo=4, alcance=8):
        self.G, self.idx, self.passo = G, idx, passo
        ny, nx = G["ny"], G["nx"]
        mk = np.zeros(ny * nx, bool)
        mk[idx] = True
        mk = mk.reshape(ny, nx)
        d, (self.iy, self.ix) = ndi.distance_transform_edt(~mk, return_indices=True)
        self.perto = (d <= alcance) & G["area"]

    def grade(self, v, vazio=-1):
        G = self.G
        dt = np.float32 if np.issubdtype(np.asarray(v).dtype, np.floating) else np.int16
        g = np.full(G["ny"] * G["nx"], vazio, dt)
        g[self.idx] = v
        g = g.reshape(G["ny"], G["nx"])[self.iy, self.ix]
        g[~self.perto] = vazio
        return g[::self.passo, ::self.passo]


def mostra(ax, g, paleta, titulo, fs=12, extent=None):
    """Mapa categórico (classes ou domínios). Valores < 0 ficam em branco."""
    ax.imshow(np.ma.masked_less(g, 0), origin="lower", extent=extent, cmap=ListedColormap(paleta),
              vmin=-0.5, vmax=len(paleta) - 0.5, interpolation="nearest")
    ax.set_title(titulo, fontsize=fs)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#999")


def mostra_continuo(ax, g, cmap, titulo, vmin=0, vmax=1, fs=12, extent=None):
    im = ax.imshow(np.ma.masked_invalid(g), origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_title(titulo, fontsize=fs)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.colorbar(im, ax=ax, fraction=0.04)


def legenda_classes(fig, ncol=5, fs=11):
    fig.legend(handles=[Patch(color=cfg.PALETA_CLASSES[k], label=cfg.NOMES_PT[c]) for k, c in enumerate(cfg.CLASSES)],
               loc="lower center", ncol=ncol, fontsize=fs, frameon=False, title="Classes do mapa geológico 1:1M")


def virgula(v, casas=3):
    """Número com vírgula decimal, como nos slides."""
    return f"{v:.{casas}f}".replace(".", ",")
