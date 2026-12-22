# Avaliação Tópicos de IA · mapeamento litológico preditivo em Carajás

> **Nesta cópia do repositório:** o pipeline está em `pipeline/` (versão final, gama em asinh) e `resultados/` traz só os relatórios `NN_*.txt`, a `tabela_resultados.csv` e as `figuras/`. As pastas `dados/` (grades de 125 m, cerca de 345 MB) e `referencia/` (notebooks originais do E1 e do E2) e os GeoTIFFs não sobem para o GitHub por tamanho; para rodar, coloque as grades em `dados/grade_recorte/` e `dados/geologia/` conforme `dados/MANIFESTO.csv` e a tabela abaixo.


Pasta única com os dados processados, um pipeline reprodutível e os resultados que unem o trabalho E1 (supervisionado) e o E2 (não supervisionado e supervisionado) num **mesmo protocolo**. Nenhum arquivo fora desta pasta foi alterado.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `dados/grade_recorte/` | Grades de 125 m extraídas de `programa_v8.zip` (saídas do Notebook 1 do E1): `area_estudo.npz`, `atributos_125m.npz`, `atributos_tratados_125m.npz`, `bouguer_residual_125m.npz`, `rotulos_125m.npz`, `dobras_blocos.npz` (partição antiga do E1, só para consulta). |
| `dados/geologia/` | Mapa geológico 1:1M do SGB recortado na área (`geologia_1M_recortada.*`, campo `grupo_lito` com as 9 classes + OUTRAS). |
| `dados/MANIFESTO.csv` | Nome, tamanho, SHA-256 e origem de cada arquivo de dados. |
| `referencia/` | Cópias, só para consulta, dos notebooks originais: E1 v2 (hold-out 80/20), E1 v1 (5 folds, com `pipeline_carajas.py`), E2 finais (`E2_preparo`, `E2_supervisionado_final`, `E2_nao_supervisionado_final`) e os relatórios `.txt` do E1. |
| `pipeline/` | `config.yaml` (todos os parâmetros), `run.py` (etapas selecionáveis), pacote `carajas/` (um módulo por etapa) e `extras/extensao_levantamentos.py`. |
| `00_executar_tudo.ipynb` | Notebook que chama `pipeline/run.py` etapa por etapa e mostra cada relatório e as figuras. |
| `notebooks/colab_cnn_completa.ipynb` | CNN completa (janela 63, 100 mil células, 40 épocas) no Google Colab com GPU. |
| `requirements.txt` | Pacotes e versões mínimas testadas. |
| `artigo/` | `CONTEXTO_GEOLOGICO.md`, `DADOS.md` e `referencias.bib` (rascunhos das seções de geologia e dados do artigo). |
| `resultados/` | Relatórios `NN_*.txt`, `tabela_resultados.csv` (tabela única, formato longo), GeoTIFFs do mapa, `figuras/` (inglês, prontas para o artigo), `extensao_levantamentos.md/.png`, `logs/`. `resultados/cache/` guarda os intermediários (pode ser apagada e refeita). |

### Dados brutos (não copiados)
Os `.XYZ` brutos ficam em `programa_v8.zip/entradas/` (e repetidos em `entrega_regiao_intersecao/1123_XYZ/`):
- **Levantamento 1123** (gravimetria + magnetometria; `1123_GravLine`, `1123_GravTie`, `1123_MagLine`, `1123_MagTie`). Relatório final: `programas_v5/programas/1123_Relatorio_Final.pdf`.
- **Levantamento 1125** (gamaespectrometria + magnetometria; `1125_GamaLine`, `1125_GamaTie`, `1125_MagLine`, `1125_MagTie`). Relatório final: `programas_v5/programas/1125_Relatorio_Final_cprm.pdf`.
A área de estudo é a interseção dos dois levantamentos com o mapa 1:1M (63.511 km², 4.064.898 células de 125 m). A extensão de cada levantamento fora dela está em `resultados/extensao_levantamentos.md`.

## Como rodar
Ambiente: conda `geo` (Python 3.11 com numpy, scipy, scikit-learn 1.9, xgboost 3.2, geopandas, rasterio, matplotlib, pyyaml e PyTorch 2.15 CPU; lista em `requirements.txt`). A partir desta pasta (ou pelo notebook `00_executar_tudo.ipynb`):

```bash
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 01 02 03
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 04 05 --modelos XGB RF RF_XY VIZINHO --blocos 20 60
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 04b --modelos XGB RF --blocos 20
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 06 07 08 05 09
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 10 11 12 13            # componentes do enunciado do bloco E
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 04c --blocos 20         # CNN reduzida (CPU, ~1,5 h)
~/anaconda3/envs/geo/bin/python pipeline/run.py --etapas 05 09
```
`--set chave=valor` sobrepõe o `config.yaml` sem editá-lo (ex.: `--set modelos.CNN.patch=31 modelos.CNN.folds=[0,1]`).
`--tudo` roda todas as etapas com a configuração padrão. Toda aleatoriedade sai de `semente` em `config.yaml` (com sub-sementes fixas por etapa, bloco e fold), e todos os modelos de um mesmo fold usam a **mesma** amostra de treino, o que torna as comparações pareadas.

| Etapa | O que faz |
|---|---|
| 01 dados | Lê a grade, **re-rasteriza** o shapefile (centro da célula; confere 100% com `rotulos_125m.npz` do E1), 9 classes (OUTRAS fora), máscara de medida direta, distância aos contatos. |
| 02 atributos | 8 atributos do E1 (Kperc, eU, eTh, MAGIGRF, log10 ASA, BOUG, GBOUG, BOUGRES σ=20 km) + média e desvio em janelas 5/17/31/63 células para Kperc, eU, eTh, MAGIGRF, ASA (48 colunas). Opção `incluir_interpoladas`. |
| 03 partição | CV espacial k=5 por blocos de 20, 40, 60 e 80 km; sorteio de blocos que equilibra as classes (melhor de 300, critério do E1); faixa de exclusão = max(4 km, raio da maior janela) = 4 km. |
| 04 modelos | RF (150 árvores, folha 5, balanced_subsample), XGBoost (300, prof. 6, taxa 0,1, pesos balanceados), regressão logística, linhas de base sem geofísica (RF só com x,y; vizinho rotulado mais próximo) e XGBoost geofísica + x,y. Treino de 100 mil células por fold. |
| 04c CNN | CNN 2D (3 blocos conv. + pooling global) sobre janelas 63×63 dos 8 canais + máscara; parada antecipada no fold seguinte; versão reduzida na CPU (30 mil células, até 10 épocas); conjunto CNN+XGBoost (média das probabilidades). |
| 04b ajuste | Busca aleatória **aninhada** de hiperparâmetros (XGBoost e RF); o fold externo nunca entra na escolha. |
| 05 avaliação | F1 macro, acurácia balanceada, F1 por classe, por fold e média ± desvio; diferenças pareadas por fold; F1 a mais de 1 km dos contatos; ECE; medidas × interpoladas (se incluídas). |
| 06 calibração | ECE e Brier antes e depois de calibração isotônica ajustada num fold interno. |
| 07 mapa | Probabilidades fora do fold para toda a área, entropia normalizada, discordância confiante; GeoTIFF (EPSG:31982) + figura. |
| 08 não supervisionado | K-means e GMM (K=7) nos mesmos 48 atributos; ARI/NMI com a geologia contra modelo nulo de 50 deslocamentos de 20–60 km e contra o piso de posição. |
| 09 figuras | Figuras em inglês, eixos UTM em km, barra de escala, norte, paleta Paul Tol *muted* (segura para daltônicos). Figuras 1–5 do protocolo e 6–9 do bloco E. |
| 10 aleatória | Divisão aleatória de células 80/20 estratificada (5 repetições) para RF, XGBoost e vizinho mais próximo; ganho ilusório = F1 aleatório − F1 por blocos. |
| 11 SHAP | TreeSHAP exato (pred_contribs do XGBoost) nas células de teste de cada fold; importância por classe, atributo, escala e fonte, com o sentido (valor alto favorece ou desfavorece a classe). |
| 12 domínios E2 | GMM K=7 ajustado só no treino de cada fold; as 7 probabilidades entram no XGBoost (XGB_GMM); comparação pareada por fold com 20 e 60 km. |
| 13 incerteza | Ensemble de 5 sementes do XGBoost (semente e amostra de treino); desvio entre membros, entropia, AUROC da incerteza contra o erro e curvas por distância ao contato. |

## Incoerências entre E1 e E2 corrigidas

| Incoerência | E1 | E2 | No pipeline |
|---|---|---|---|
| Células usadas | só medida direta | células interpoladas também | só medida direta por padrão; `incluir_interpoladas: true` reproduz o E2 e separa as métricas medidas × interpoladas |
| Atributos | 8 + média e desvio em 4 janelas (48 col.) | 6 transformados (clr, log) + desvio só na janela 63, só Bouguer | 48 colunas do E1, as mesmas no supervisionado e no não supervisionado |
| Partição | blocos de 20 km; v2 com um único hold-out 80/20 | blocos de 20 km, 70/15/15 desbalanceado; teste com 60 km derrubou o F1 | CV k=5 em 4 tamanhos de bloco (20–80 km), folds equilibrados por classe, faixa de 4 km |
| Bloco × alcance do variograma (~78 km, E2) | 20 km ≪ alcance | 20 km ≪ alcance | o F1 é relatado em função do tamanho do bloco, até 80 km |
| Estimativa única | um hold-out | um split | média ± desvio entre 5 folds e diferenças pareadas por fold |
| Linhas de base | RF só célula; divisão aleatória | piso de posição (K-means x,y) no não supervisionado | duas linhas de base sem geofísica (x,y e vizinho mais próximo) avaliadas no MESMO protocolo |
| Hiperparâmetros | busca aninhada só em modo de teste; RF e CNN nunca ajustados | só curva de folha do RF e parada antecipada | etapa 04b, aninhada e honesta |
| Modelo nulo do não supervisionado | — | piso de posição | deslocamento do mapa (50 × 20–60 km) + piso de posição |
| Calibração | ECE medido no teste, sem calibração | — | isotônica num fold interno, ECE antes × depois |

## O que ficou de fora
- **E3** (MT sintético, `E3_repositorio.zip`): outro problema (inversão), fora deste pipeline.
- **CNN completa**: na CPU roda a versão reduzida (etapa 04c). A completa, e o ajuste aninhado de taxa e dropout (`carajas/ajuste.py`), ficam para o Colab com GPU (`notebooks/colab_cnn_completa.ipynb`).
- Etapas exploratórias do E1 (autoencoder, UMAP, SHAP, suavização) e do E2 (t-SNE, SOM, JM, SSIM): continuam nos notebooks em `referencia/`.
- Variograma: o alcance de ~78 km vem do E2 e não foi recalculado aqui.

## Resultados
Ver `RESULTADOS.md` (resumo) e `MODIFICACOES.md` (o que mudou, por quê e próximos passos até a publicação).
