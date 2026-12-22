"""Etapa 09 · Figuras para o artigo: rótulos em português, coordenadas UTM (km), barra de escala, seta de norte
e paleta segura para daltônicos (Paul Tol 'muted')."""
import csv

import numpy as np

from .dados import grade
from .util import NOMES_PT as NOMES_EN, PALETA, log

NOMES_MODELO = {"XGB": "XGBoost", "RF": "Random forest", "LOGIT": "Regressão logística", "RF_XY": "RF só com x, y (sem geofísica)",
                "VIZINHO": "Vizinho rotulado mais próximo (sem geofísica)", "XGB_GEO_XY": "XGBoost geofísica + x, y", "XGB_aj": "XGBoost (ajustado, aninhado)", "RF_aj": "Random forest (ajustado, aninhado)",
                "XGB_GMM": "XGBoost + domínios GMM do E2", "XGB_ENS": "XGBoost, conjunto de 5 sementes", "CNN": "CNN 2D (janelas 63×63)",
                "CNN_XGB": "CNN + XGBoost (média)"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
    return plt


def _eixos_mapa(ax, G):
    ax.set_xlabel("Leste (km, UTM 22S, SIRGAS 2000)")
    ax.set_ylabel("Norte (km)")
    ax.set_aspect("equal")
    e = [v / 1000 for v in G["extent"]]
    x0, y0 = e[1] - 70, e[2] + 12
    ax.plot([x0, x0 + 50], [y0, y0], color="k", lw=3, solid_capstyle="butt")
    ax.text(x0 + 25, y0 + 4, "50 km", ha="center", fontsize=8)
    ax.annotate("N", xy=(e[1] - 12, e[3] - 12), xytext=(e[1] - 12, e[3] - 35), ha="center", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="k"))


def _imshow_classes(ax, grid, G, classes):
    from matplotlib.colors import ListedColormap
    ext = [v / 1000 for v in G["extent"]]
    ax.imshow(np.ma.masked_less(grid, 0), origin="lower", extent=ext, cmap=ListedColormap(PALETA[:len(classes)]),
              vmin=-0.5, vmax=len(classes) - 0.5, interpolation="nearest")


def _legenda_classes(fig, classes):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=PALETA[k], label=NOMES_EN.get(c, c)) for k, c in enumerate(classes)],
               loc="lower center", ncol=3, fontsize=8, frameon=False)


def ler_tabela(cfg):
    arq = cfg["caminhos"]["resultados"] / "tabela_resultados.csv"
    with arq.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def etapa09(cfg):
    plt = _plt()
    G = grade(cfg)
    classes = cfg["dados"]["classes"]
    out = cfg["caminhos"]["resultados"] / "figuras"
    base = np.load(cfg["caminhos"]["cache"] / "base.npz")
    T = ler_tabela(cfg)

    # 1. mapa de rótulos + cobertura medida
    fig, axs = plt.subplots(1, 2, figsize=(11, 7.5))
    _imshow_classes(axs[0], base["rotulos"], G, classes)
    axs[0].set_title("(a) Mapa geológico 1:1M (SGB), 9 classes, grade de 125 m")
    ext = [v / 1000 for v in G["extent"]]
    med = np.where(G["area"], base["medido"].astype(float), np.nan)
    axs[1].imshow(med, origin="lower", extent=ext, cmap=plt.matplotlib.colors.ListedColormap(["#DDDDDD", "#332288"]), interpolation="nearest")
    axs[1].set_title("(b) Células com medida direta (escuro) e interpoladas")
    for ax in axs:
        _eixos_mapa(ax, G)
    _legenda_classes(fig, classes)
    fig.subplots_adjust(bottom=0.17)
    fig.savefig(out / "fig1_labels_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. F1 macro (média ± dp entre folds) × tamanho do bloco
    import collections
    d = collections.defaultdict(dict)
    for r in T:
        if r["etapa"] == "05" and r["metrica"] == "f1_macro" and r["fold"] in ("media", "desvio"):
            d[(r["modelo"], int(r["bloco_km"]))][r["fold"]] = float(r["valor"])
    modelos = [m for m in NOMES_MODELO if any(k[0] == m for k in d) and m not in ("XGB_GMM", "XGB_ENS", "CNN", "CNN_XGB")]
    cores = {"XGB": "#332288", "RF": "#117733", "LOGIT": "#999933", "RF_XY": "#CC6677", "VIZINHO": "#882255", "XGB_aj": "#88CCEE", "RF_aj": "#44AA99", "XGB_GEO_XY": "#DDCC77"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for j, m in enumerate(modelos):
        bs = sorted(b for (mm, b) in d if mm == m)
        mu = [d[(m, b)]["media"] for b in bs]
        sd = [d[(m, b)]["desvio"] for b in bs]
        ax.errorbar(np.array(bs) + (j - len(modelos) / 2) * 0.8, mu, yerr=sd, marker="o", capsize=3, color=cores.get(m, "k"),
                    ls="--" if m in ("RF_XY", "VIZINHO") else "-", label=NOMES_MODELO[m])
    ax.axvline(78, color="grey", lw=0.8, ls=":")
    ax.text(78.5, ax.get_ylim()[1], "alcance do variograma ≈ 78 km", fontsize=7, va="top", color="grey")
    ax.set_xlabel("Tamanho do bloco espacial (km); VC de 5 folds, faixa de 4 km")
    ax.set_ylabel("F1 macro (média ± dp entre folds)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(out / "fig2_f1_vs_block_size.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. F1 por classe (XGB e RF, blocos 20 km)
    fc = collections.defaultdict(list)
    for r in T:
        if r["etapa"] == "05" and r["metrica"] == "f1_classe" and r["bloco_km"] == str(cfg["mapa"]["bloco_km"]):
            v = float(r["valor"])
            if np.isfinite(v):
                fc[(r["modelo"], r["classe"])].append(v)
    if fc:
        fig, ax = plt.subplots(figsize=(7.5, 4))
        ms_ = [m for m in ("XGB", "RF", "RF_XY", "VIZINHO") if any(k[0] == m for k in fc)]
        x = np.arange(len(classes))
        w = 0.8 / len(ms_)
        for j, m in enumerate(ms_):
            mu = [np.mean(fc[(m, c)]) if fc[(m, c)] else np.nan for c in classes]
            sd = [np.std(fc[(m, c)], ddof=1) if len(fc[(m, c)]) > 1 else 0 for c in classes]
            ax.bar(x + (j - (len(ms_) - 1) / 2) * w, mu, w, yerr=sd, capsize=2, color=cores.get(m), label=NOMES_MODELO[m])
        ax.set_xticks(x, [NOMES_EN[c] for c in classes], rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(f"F1 (média ± dp, blocos de {cfg['mapa']['bloco_km']} km)")
        ax.legend(fontsize=7, frameon=False)
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(out / "fig3_f1_per_class.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # 4. mapa OOF, entropia e discordância confiante
    arq = cfg["caminhos"]["cache"] / f"mapa_{cfg['mapa']['modelo']}_{int(cfg['mapa']['bloco_km'])}km.npz"
    if arq.is_file():
        M = np.load(arq)
        fig, axs = plt.subplots(1, 3, figsize=(16, 7.5))
        _imshow_classes(axs[0], M["pred"], G, classes)
        axs[0].set_title(f"(a) Previsão fora do fold ({NOMES_MODELO[cfg['mapa']['modelo']]}, blocos de {cfg['mapa']['bloco_km']} km)")
        im = axs[1].imshow(M["entropia"], origin="lower", extent=ext, cmap="cividis", vmin=0, vmax=1, interpolation="nearest")
        axs[1].set_title("(b) Entropia normalizada (0 = certeza, 1 = uniforme)")
        fig.colorbar(im, ax=axs[1], shrink=0.6)
        from matplotlib.colors import ListedColormap
        dsc = M["discordancia"].astype(float)
        dsc[dsc < 0] = np.nan
        axs[2].imshow(dsc, origin="lower", extent=ext, cmap=ListedColormap(["#EEEEEE", "#DDCC77", "#882255"]), vmin=-0.5, vmax=2.5, interpolation="nearest")
        axs[2].set_title(f"(c) Discordância com o mapa 1:1M\n(claro: concorda; amarelo: incerta; roxo: confiante, H < {cfg['mapa']['entropia_baixa']})")
        for ax in axs:
            _eixos_mapa(ax, G)
        _legenda_classes(fig, classes)
        fig.subplots_adjust(bottom=0.15)
        fig.savefig(out / "fig4_oof_map_entropy_disagreement.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # 5. diagrama de confiabilidade
    arq = cfg["caminhos"]["cache"] / f"calibracao_{cfg['mapa']['modelo']}_{int(cfg['mapa']['bloco_km'])}km.npz"
    if arq.is_file():
        C = np.load(arq)
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        for chave, cor, rot in (("antes", "#CC6677", "sem calibração"), ("depois", "#332288", "isotônica (fold interno)")):
            a = C[chave]
            ax.plot(a[:, 0], a[:, 1], "o-", color=cor, ms=3, label=rot)
        ax.set_xlabel("Confiança média (probabilidade da classe prevista)")
        ax.set_ylabel("Acurácia observada")
        ax.legend(fontsize=7, frameon=False)
        ax.set_aspect("equal")
        fig.savefig(out / "fig5_reliability.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    figuras_bloco_e(cfg, plt, G, T, out)
    log(f"figuras gravadas em {out}")


def figuras_bloco_e(cfg, plt, G, T, out):
    """Figuras 6 a 9: divisão aleatória × blocos, SHAP por classe, diferenças pareadas e incerteza."""
    import collections
    classes = cfg["dados"]["classes"]
    cores = {"XGB": "#332288", "RF": "#117733", "VIZINHO": "#882255", "XGB_GMM": "#44AA99", "CNN": "#CC6677",
             "CNN_XGB": "#AA4499", "XGB_ENS": "#88CCEE", "XGB_GEO_XY": "#DDCC77"}
    # 6. divisão aleatória × CV espacial
    d = collections.defaultdict(dict)
    for r in T:
        if r["metrica"] == "f1_macro" and r["fold"] in ("media", "desvio") and (
                (r["etapa"] == "05" and r["modelo"] in ("RF", "XGB", "VIZINHO")) or r["etapa"] == "10"):
            d[(r["modelo"], r["bloco_km"])][r["fold"]] = float(r["valor"])
    if any(k[1] == "aleatoria" for k in d):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        xs = ["aleatoria"] + [str(b) for b in cfg["particao"]["blocos_km"]]
        rot = ["Aleatória\n80/20"] + [f"blocos\n{b} km" for b in cfg["particao"]["blocos_km"]]
        for j, m in enumerate(("XGB", "RF", "VIZINHO")):
            mu = [d.get((m, x), {}).get("media", np.nan) for x in xs]
            sd = [d.get((m, x), {}).get("desvio", np.nan) for x in xs]
            ax.errorbar(np.arange(len(xs)) + (j - 1) * 0.08, mu, yerr=sd, marker="o", capsize=3, color=cores[m],
                        ls="--" if m == "VIZINHO" else "-", label=NOMES_MODELO[m])
        ax.axvspan(-0.4, 0.4, color="#EEEEEE", zorder=0)
        ax.set_xticks(np.arange(len(xs)), rot)
        ax.set_ylabel("F1 macro (média ± dp, 5 folds)")
        ax.set_ylim(0, 1.02)
        ax.set_title("Divisão aleatória × VC em blocos espaciais: ganho ilusório", fontsize=9)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.grid(alpha=0.3)
        fig.savefig(out / "fig6_random_vs_spatial_cv.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    # 7. SHAP por classe
    arq = cfg["caminhos"]["cache"] / f"shap_XGB_{int(cfg['shap']['bloco_km'])}km.npz"
    if arq.is_file():
        S = np.load(arq)
        fa_ = S["imp_at"] / S["imp_at"].sum(1, keepdims=True)
        fe_ = S["imp_esc"] / S["imp_esc"].sum(1, keepdims=True)
        rot_at = {"Kperc": "K", "eU": "eU", "eTh": "eTh", "MAGIGRF": "CMA", "ASA": "log ASA", "BOUG": "Bouguer", "GBOUG": "grad. Bouguer", "BOUGRES": "Bouguer resid."}
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[8, 5]))
        im = axs[0].imshow(100 * fa_, cmap="YlGnBu", aspect="auto", vmin=0)
        for i in range(fa_.shape[0]):
            for j in range(fa_.shape[1]):
                sgn = "+" if S["sentido"][i, j] > 0.1 else ("−" if S["sentido"][i, j] < -0.1 else "")
                axs[0].text(j, i, f"{100 * fa_[i, j]:.0f}{sgn}", ha="center", va="center", fontsize=6.5,
                            color="white" if fa_[i, j] > 0.6 * fa_.max() else "black")
        axs[0].set_xticks(range(fa_.shape[1]), [rot_at.get(str(a), str(a)) for a in S["atributos"]], rotation=35, ha="right")
        axs[0].set_yticks(range(len(classes)), [NOMES_EN[c] for c in classes])
        axs[0].set_title("(a) |SHAP| médio por canal (% do total da classe; sinal: valor alto favorece (+) / desfavorece (−) a classe)", fontsize=8)
        fig.colorbar(im, ax=axs[0], shrink=0.8)
        im = axs[1].imshow(100 * fe_, cmap="YlOrBr", aspect="auto", vmin=0)
        for i in range(fe_.shape[0]):
            for j in range(fe_.shape[1]):
                axs[1].text(j, i, f"{100 * fe_[i, j]:.0f}", ha="center", va="center", fontsize=6.5)
        esc = [("célula" if str(e) == "célula" else f"{int(e) * G['dx'] / 1000:.1f} km") for e in S["escalas"]]
        axs[1].set_xticks(range(len(esc)), esc, rotation=35, ha="right")
        axs[1].set_yticks(range(len(classes)), [])
        axs[1].set_title("(b) por escala da janela (célula inclui a gravimetria)", fontsize=8)
        fig.colorbar(im, ax=axs[1], shrink=0.8)
        fig.tight_layout()
        fig.savefig(out / "fig7_shap_per_class.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    # 8. diferenças pareadas por fold contra o XGBoost
    pares = collections.defaultdict(list)
    for r in T:
        if r["etapa"] == "05_pareado" and r["fold"] not in ("media",) and r["metrica"] == "delta_f1_vs_XGB":
            pares[(r["modelo"], int(r["bloco_km"]))].append(float(r["valor"]))
    sel = [(m, b) for m, b in (("XGB_GMM", 20), ("XGB_GMM", 60), ("CNN", 20), ("CNN_XGB", 20), ("XGB_ENS", 20), ("XGB_GEO_XY", 20), ("XGB_GEO_XY", 60))
           if pares.get((m, b))]
    if sel:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for j, (m, b) in enumerate(sel):
            v = np.array(pares[(m, b)])
            ax.scatter(np.full(len(v), j) + np.linspace(-0.12, 0.12, len(v)), v, color=cores.get(m, "k"), s=18, zorder=3)
            ax.hlines(v.mean(), j - 0.25, j + 0.25, color="k", lw=1.5, zorder=4)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(range(len(sel)), [f"{NOMES_MODELO[m]}\n{b} km (n={len(pares[(m, b)])})" for m, b in sel], fontsize=6.5, rotation=20, ha="right")
        ax.set_ylabel("Δ F1 macro em relação ao XGBoost (por fold)")
        ax.set_title("Diferenças pareadas por fold espacial (mesmos folds, mesma amostra de treino)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        fig.savefig(out / "fig8_paired_differences.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    # 9. incerteza: ensemble de sementes, entropia × erro e distância ao contato
    b = int(cfg["incerteza"]["bloco_km"])
    a1, a2 = cfg["caminhos"]["cache"] / f"incerteza_curvas_{b}km.npz", cfg["caminhos"]["cache"] / f"incerteza_XGB_ENS_{b}km.npz"
    if a1.is_file() and a2.is_file():
        C, U = np.load(a1), np.load(a2)
        fig = plt.figure(figsize=(14, 5.2))
        ax1 = fig.add_subplot(1, 3, 1)
        cv = C["curva"]
        ax1.plot(cv[:, 0], cv[:, 1], "o-", color="#332288", label="taxa de erro")
        ax1.plot([0, 1], [0, 1], ":", color="grey", lw=0.8)
        ax1b = ax1.twinx()
        ax1b.plot(cv[:, 0], cv[:, 2], "s--", color="#CC6677", ms=3, label="dp do conjunto")
        ax1b.set_ylabel("dp médio entre membros", color="#CC6677")
        ax1.set_xlabel("Entropia normalizada (média do decil)")
        ax1.set_ylabel("Taxa de erro (fora do fold)")
        ax1.set_title("(a) Erro × entropia (XGBoost, 5 sementes, VC de 20 km)", fontsize=8)
        ax2 = fig.add_subplot(1, 3, 2)
        pdist = C["por_dist"]
        rot = [f"{a:g}–{bb:g}" if np.isfinite(bb) else f">{a:g}" for a, bb in pdist[:, :2]]
        x = np.arange(len(rot))
        ax2.plot(x, pdist[:, 3], "o-", color="#332288", label="taxa de erro")
        ax2.plot(x, pdist[:, 4], "s-", color="#117733", label="entropia média")
        ax2.plot(x, 5 * pdist[:, 5], "^--", color="#CC6677", label="dp do conjunto × 5")
        ax2.set_xticks(x, rot)
        ax2.set_xlabel("Distância ao contato mapeado (km)")
        ax2.set_title("(b) Incerteza e erro perto dos contatos", fontsize=8)
        ax2.legend(fontsize=7, frameon=False)
        ax2.grid(alpha=0.3)
        ax3 = fig.add_subplot(1, 3, 3)
        g = np.full(G["ny"] * G["nx"], np.nan, dtype=np.float32)
        g[U["idx"]] = U["desvio"].astype(np.float32)
        ext = [v / 1000 for v in G["extent"]]
        im = ax3.imshow(g.reshape(G["ny"], G["nx"]), origin="lower", extent=ext, cmap="magma_r", vmin=0,
                        vmax=float(np.nanpercentile(g, 99)), interpolation="nearest")
        fig.colorbar(im, ax=ax3, shrink=0.7, label="dp da probabilidade da classe prevista")
        ax3.set_title("(c) Dispersão do conjunto nas células medidas (linhas de voo)", fontsize=8)
        _eixos_mapa(ax3, G)
        fig.tight_layout()
        fig.savefig(out / "fig9_uncertainty_ensemble.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
