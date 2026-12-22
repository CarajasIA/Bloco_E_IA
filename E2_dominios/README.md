# Domínios geofísicos não supervisionados em Carajás (E2)

**PPGGF0123 · Tópicos de IA · 2026.2 · Bloco E · trabalho E2 · Saulo Vinicius**

Neste trabalho as células de uma grade de 125 m da Província Carajás foram agrupadas pelas suas propriedades geofísicas (através de dados de gamaespectrometria, magnetometria e gravimetria) sem os rótulos litológicos, com cinco métodos não supervisionados (K-means, GMM, SOM, autoencoder + GMM e UMAP + K-means). Depois comparo os mapas de domínios com o mapa geológico 1:1M do SGB, com um mapa deslocado (modelo nulo) e com um mapa feito só com a posição (piso de posição).

O gama (K, eU, eTh) entra sem o corte de extremos do E1, suavizado (gaussiana de 125 m) e em asinh(x/s), com s = percentil 1 dos valores positivos. O asinh se comporta como log nos valores altos e aceita os valores ≤ 0 do eU sem precisar de piso. Essa forma foi escolhida depois de testar 15 formas de pré-processamento e mais 6 variantes de piso e corte (ver `docs/DECISOES.md`, itens 4 a 6).

## Resultado principal

Médias de 5 rodadas por método (no GMM, cada rodada é a melhor de 10 inícios), nas 972.427 células com medida direta:

| Método | Atributos | K | ARI (± dp) | Ganho sobre o deslocado | F1 dos contatos | Silhueta | Estabilidade |
|---|---|---|---|---|---|---|---|
| K-means | 23 | 9 | 0,151 ± 0,004 | 0,070 | 0,360 | 0,111 | 0,81 |
| GMM | 23 | 9 | **0,205** ± 0,013 | **0,090** | 0,378 | 0,102 | 0,58 |
| SOM | 23 | 9 | 0,179 ± 0,013 | 0,087 | 0,386 | 0,122 | 0,62 |
| UMAP | 48 | 6 | 0,143 ± 0,010 | 0,050 | 0,358 | 0,056 | 0,73 |
| Autoencoder | 23 | 9 | 0,182 ± 0,022 | 0,081 | 0,370 | 0,072 | 0,53 |
| Piso de posição (só x, y) | 2 | 9 | 0,199 | – | – | – | – |

- O **GMM** é o único que passa o piso de posição e é o de maior ganho sobre o mapa deslocado.
- Todos os métodos ficam acima do mapa deslocado (ganho > 0): os domínios estão no lugar certo além do que a forma deles explica. Mas nenhum passa muito da posição: só com aerogeofísica o mapa 1:1M não é recuperado sem supervisão.
- Em relação à versão com ln e piso, o SOM (0,166 → 0,179) e o autoencoder (0,165 → 0,182) melhoraram, o K-means e o GMM ficaram iguais e o UMAP caiu (0,162 → 0,143). Sumiu o domínio artificial de "eU no piso".
- Os domínios do GMM como atributo extra do E1 (XGBoost) não mudam o F1 (20 km: 0,510 → 0,514; 60 km: 0,331 → 0,332), dentro da variação entre folds.

## Estrutura

| Pasta / arquivo | Conteúdo |
|---|---|
| `notebooks/01_preparo_e_atributos.ipynb` | células usadas, o que veio tratado do E1, corte desfeito, negativos e ruído do gama, suavização + asinh, atributos e z-score |
| `notebooks/02_metodos_nao_supervisionados.ipynb` | os cinco métodos, cada um explicado, com 5 rodadas (GMM: 50 inícios) |
| `notebooks/03_avaliacao_e_figuras.ipynb` | métricas, modelo nulo, piso de posição, estabilidade, mapas, composição, perfil, incerteza, por classe e por contato |
| `e2carajas/` | o código dos notebooks, um módulo por tema (`config`, `dados`, `atributos`, `metodos`, `metricas`, `figuras`), todo comentado |
| `scripts/rodar_dominios.py`, `scripts/rodar_tudo.sh` | rodam os métodos pelo terminal, em paralelo e retomáveis |
| `docs/DECISOES.md` | **por que** cada escolha: só células medidas, grade de 125 m, pré-processamento, corte desfeito, asinh em vez de log com piso, sem clr, sem balanceamento, contagem total e ar livre |
| `resultados/tabelas/` | métricas (por método, por rodada, por classe, por contato) e os testes de pré-processamento |
| `resultados/figuras/` | figuras do E2 |
| `resultados/rotulos_finais.npz` | o mapa de domínios final de cada método (rodada central), para refazer as figuras sem rodar os métodos |
| `dados/LEIAME.md` | os 5 arquivos de entrada (não estão no git), com SHA-256 |

## Como rodar

1. Ambiente (Python 3.11): `pip install -r requirements.txt`
2. Coloque os 5 `.npz` em `dados/` (ver `dados/LEIAME.md`).
3. Rode os notebooks em ordem, de dentro da pasta `notebooks/`:
   - `01` (~30 s) grava `resultados/atributos_asinh.npz`;
   - `02` roda os métodos (~35 min no total em paralelo).
   - `03` (~10 min) gera as tabelas e as figuras.

Todas as sementes são fixas, e os parâmetros ficam em `e2carajas/config.py`. Os números acima são da rodada final, feita no meu notebook com o mesmo código (`resultados/rotulos/`). Em outra máquina o K-means e o GMM podem cair em mínimos um pouco diferentes por causa da biblioteca numérica; não é diferença de código.

## Dados

Levantamentos aerogeofísicos 1123 (gravimetria e magnetometria) e 1125 (gamaespectrometria e magnetometria) do SGB/CPRM e mapa geológico do Brasil ao milionésimo (SGB), na interseção das três coberturas (63.511 km²). A grade de 125 m (bruta e tratada), o tratamento de picos, o log10 do sinal analítico e a Bouguer residual vêm do E1 (Notebook 1); o resumo está em `docs/DECISOES.md`.
