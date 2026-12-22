# ──────────────────────────────────────────────────────────────────────
# config.py · PAINEL DE CONTROLE DO E2
# PROPÓSITO : Junta num lugar só todos os parâmetros que eu usei na versão final do E2
#             (pastas, classes, atributos, métodos, sementes e métricas).
# FINALIDADE: Os notebooks e o script de linha de comando leem daqui, então mudar um valor
#             aqui muda o mesmo valor em todo lugar.
# AÇÃO      : Só editar se for testar outra configuração. Os valores abaixo são os da rodada final
#             (gama sem corte, suavizado e em asinh), que é a versão final do artigo.
# ──────────────────────────────────────────────────────────────────────
import os
from pathlib import Path

# ── 1. ONDE ESTÃO OS DADOS E ONDE SAEM OS RESULTADOS ─────────────────────
# A pasta do repositório é a pasta acima de e2carajas/. Dá para apontar os dados para outro lugar
# com a variável de ambiente E2_DADOS (útil no Colab ou se os .npz estiverem num HD externo).
RAIZ = Path(__file__).resolve().parents[1]
PASTA_DADOS = Path(os.environ.get("E2_DADOS", RAIZ / "dados"))
PASTA_RESULTADOS = Path(os.environ.get("E2_RESULTADOS", RAIZ / "resultados"))
PASTA_ROTULOS = PASTA_RESULTADOS / "rotulos"          # um .npz por método e semente (rodadas retomáveis)
PASTA_FIGURAS = PASTA_RESULTADOS / "figuras"
PASTA_TABELAS = PASTA_RESULTADOS / "tabelas"
ARQ_ATRIBUTOS = PASTA_RESULTADOS / "atributos_asinh.npz"  # matriz pronta (sai do notebook 01)

# ── 2. AS 9 CLASSES DO MAPA GEOLÓGICO 1:1M ───────────────────────────────
# Mesma ordem e mesmos códigos do E1 (rotulos_125m.npz). Aluviões e Suíte Cateté (OUTRAS) ficam fora.
CLASSES = ["VUL_IRIRI", "VUL_SOBREIRO", "GRAN_TIPO_A", "GRANITOIDES_PP", "COB_SILICICLASTICA",
           "METASSED_PP", "EMBASAMENTO_ARQ", "AQUIRI", "SUPRACRUSTAIS_ARQ"]
NOMES_PT = {"VUL_IRIRI": "Vulcânicas Iriri", "VUL_SOBREIRO": "Vulcânicas Sobreiro", "GRAN_TIPO_A": "Granitos tipo A",
            "GRANITOIDES_PP": "Granitoides PP", "COB_SILICICLASTICA": "Cobertura siliciclástica",
            "METASSED_PP": "Metassedimentares PP", "EMBASAMENTO_ARQ": "Embasamento arqueano",
            "AQUIRI": "Grupo Aquiri", "SUPRACRUSTAIS_ARQ": "Supracrustais arqueanas"}
ABREV = {"VUL_IRIRI": "Iriri", "VUL_SOBREIRO": "Sobreiro", "GRAN_TIPO_A": "Gran. A", "GRANITOIDES_PP": "Granitoides",
         "COB_SILICICLASTICA": "Cobertura", "METASSED_PP": "Metassed.", "EMBASAMENTO_ARQ": "Embasamento",
         "AQUIRI": "Aquiri", "SUPRACRUSTAIS_ARQ": "Supracrust."}
# Paleta Paul Tol "muted" (segura para daltônicos), uma cor por classe, na ordem de CLASSES
PALETA_CLASSES = ["#CC6677", "#332288", "#DDCC77", "#117733", "#88CCEE", "#882255", "#44AA99", "#999933", "#AA4499"]
# Cores dos domínios (D1 = maior domínio). São cores "neutras" de propósito, para não sugerir uma classe.
PALETA_DOMINIOS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d", "#666666", "#1f78b4"]

# ── 3. ATRIBUTOS ─────────────────────────────────────────────────────────
# Atributos da célula herdados do E1 (já com picos tratados no Notebook 1 do E1):
ATRIB_CELULA = ["Kperc", "eU", "eTh", "MAGIGRF", "ASA", "BOUG", "GBOUG", "BOUGRES"]
ATRIB_LOG10 = ["ASA"]                       # o sinal analítico tem cauda muito pesada → log10
SIGMA_BOUGUER_RESIDUAL_KM = 20              # Bouguer residual = Bouguer − tendência gaussiana de σ = 20 km
ATRIB_CONTEXTO = ["Kperc", "eU", "eTh", "MAGIGRF", "ASA"]   # média e desvio em janelas
JANELAS = [5, 17, 31, 63]                   # células de 125 m: 0,6 · 2,1 · 3,9 · 7,9 km
GAMA = ["Kperc", "eU", "eTh"]
SIGMA_SUAVIZACAO_GAMA = 1.0                 # gaussiana de 1 célula (125 m), só no gama (ver docs/DECISOES.md)
PERCENTIL_PISO_LOG = 1                      # só da versão anterior (ln com piso), não usado
PERCENTIL_ESCALA_ASINH = 1                  # escala s do asinh = percentil 1 dos valores positivos medidos
ARQ_GRADE_BRUTA = "atributos_125m.npz"     # grade de 125 m antes do tratamento do E1 (para desfazer o corte do gama)
JANELAS_CONJUNTO_23 = (31, 63)              # conjunto principal (K-means, GMM, SOM, autoencoder): só as janelas grandes
N_AMOSTRA_PADRONIZACAO = 200_000            # células sorteadas para a média e o desvio do z-score

# ── 4. MÉTODOS NÃO SUPERVISIONADOS ───────────────────────────────────────
K = 9                                       # nº de domínios = nº de classes (comparação justa com o mapa)
K_UMAP = 6                                  # no UMAP K = 6 ficou mais estável que 9 (varredura de K no E2)
N_AMOSTRA_AJUSTE = 200_000                  # amostra de ajuste do K-means da posição e do GMM do autoencoder
KMEANS_INICIOS = 10                         # K-means: 10 inícios, ajuste em 50% das células
SEMENTES = [0, 1, 2, 3, 4]                  # 5 sementes por método (média ± desvio e estabilidade)
GMM_INICIOS_POR_RODADA = 10                 # GMM: cada "rodada" = melhor log-verossimilhança entre 10 inícios
GMM_RODADAS = 5                             # → sementes 0–49 no total
GMM_REG_COVAR = 0.1                         # regularização que estabilizou o GMM (1e-4 era instável)
SOM_GRADE = (5, 5)                          # 25 neurônios, cortados em K grupos por ligação média
SOM_EPOCAS, SOM_SIGMA = 40, (2.0, 0.6)      # raio de vizinhança cai de 2,0 para 0,6 ao longo das épocas
AE_CAMADAS = (25, 8, 25)                    # autoencoder 23 → 25 → 8 → 25 → 23; o GMM roda no espaço de 8
AE_MAX_EPOCAS = 500                         # parada antecipada (para quando a validação não melhora em 5 épocas)
UMAP_VIZINHOS, UMAP_AMOSTRA, UMAP_KNN = 100, 60_000, 24

# ── 5. MÉTRICAS ──────────────────────────────────────────────────────────
TOLERANCIA_CONTATO_CEL = 8                  # 8 células = 1 km: um contato "bate" se está a até 1 km
DESLOCAMENTO_NULO_CEL = 160                 # 160 células = 20 km: mapa de domínios deslocado (modelo nulo)
SEMENTE_AMOSTRAS = 0                        # sorteio das amostras de 200 mil (ajuste) e 20 mil (silhueta)
