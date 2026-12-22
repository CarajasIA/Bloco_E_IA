# Resultados (pipeline único, validação cruzada espacial com k = 5)

Tudo em `resultados/tabela_resultados.csv` (formato longo) e nos relatórios `resultados/NN_*.txt`. F1 macro = média ± desvio-padrão entre os 5 folds. Amostras: 972.427 células com medida direta, 48 atributos, treino de 100 mil células por fold (a mesma amostra para todos os modelos), faixa de exclusão de 4 km.

## F1 macro por modelo e tamanho de bloco

| Modelo | 20 km | 40 km | 60 km | 80 km |
|---|---|---|---|---|
| XGBoost (padrão E1) | 0,504 ± 0,058 | 0,399 ± 0,038 | 0,329 ± 0,025 | 0,308 ± 0,080 |
| Random forest (padrão E1) | 0,485 ± 0,051 | 0,382 ± 0,028 | 0,320 ± 0,023 | 0,307 ± 0,084 |
| Regressão logística | 0,421 ± 0,035 | – | – | – |
| XGBoost ajustado (aninhado) | 0,493 ± 0,049 | – | 0,331 ± 0,031 | – |
| RF ajustado (aninhado) | 0,493 ± 0,039 | – | 0,323 ± 0,026 | – |
| **Linha de base:** RF só x, y | 0,587 ± 0,031 | 0,474 ± 0,076 | 0,355 ± 0,076 | 0,267 ± 0,076 |
| **Linha de base:** vizinho rotulado mais próximo | 0,608 ± 0,039 | 0,516 ± 0,053 | 0,430 ± 0,063 | 0,332 ± 0,040 |
| XGBoost geofísica + x, y | **0,684 ± 0,045** | **0,561 ± 0,103** | **0,482 ± 0,068** | **0,442 ± 0,086** |

Diferenças pareadas contra o XGBoost (folds com Δ > 0): vizinho +0,104 (5/5) com 20 km e +0,100 (4/5) com 60 km; geofísica + x, y de +0,134 a +0,180 (5/5 em todas as escalas); ajuste XGB −0,011 (20 km) e +0,002 (60 km); ajuste RF −0,011 (20 km) e −0,006 (60 km).

F1 a mais de 1 km dos contatos (XGB): 0,550 (20 km) e 0,350 (60 km), cerca de 0,02–0,05 acima do F1 geral.

F1 por classe (XGB, 20 km): Iriri 0,72; A-type 0,65; Sobreiro 0,59; Cobertura 0,60; Embasamento 0,59; Metassed. 0,44; Granitoides PP 0,36; Aquiri 0,32; Supracrustais 0,28.

## Calibração (XGB, 20 km; isotônica num fold interno)
ECE 0,226 ± 0,034 → 0,053 ± 0,022 | Brier 0,650 → 0,576 | F1 0,476 → 0,463. O XGB ajustado já sai com ECE 0,046 (contra 0,186 no padrão).

## Mapa OOF (XGB, 20 km)
3,91 milhões de células previstas; concordância com o 1:1M de 59,5%; discordância confiante (entropia < 0,35) em 19,1% das células rotuladas. GeoTIFFs em `resultados/07_*.tif`.

## Não supervisionado (K = 7, 48 atributos)
| Método | ARI | ARI nulo (deslocamento) | p | NMI | NMI nulo | p |
|---|---|---|---|---|---|---|
| K-means | 0,098 | 0,035 ± 0,012 | 0,02 | 0,136 | 0,059 ± 0,006 | 0,02 |
| GMM | 0,090 | 0,034 ± 0,019 | 0,02 | 0,133 | 0,070 ± 0,009 | 0,02 |
| Piso de posição (K-means x, y) | 0,200 | – | – | 0,332 | – | – |

## Comparação com os números antigos
E1 v2 (hold-out único, 20 km): XGB 0,525 → na CV com 5 folds e 20 km, 0,504 ± 0,058 (compatível). E2 (RF, blocos de 60 km): 0,195 → aqui, RF com 60 km = 0,320 ± 0,023 (com os 48 atributos do E1 e folds equilibrados).

---

# Componentes do enunciado do bloco E (rodada de 16/12/2026)

Etapas 10 a 13 e 04c (`pipeline/run.py`); relatórios `resultados/10_aleatoria.txt`, `11_shap.txt`, `12_dominios_e2.txt`, `13_incerteza.txt`, `04c_cnn_20km.txt`; figuras 6 a 9 em `resultados/figuras/`.

## Divisão aleatória × CV espacial (etapa 10, fig. 6)
Divisão aleatória 80/20 estratificada, 5 repetições, treino de 100 mil células, sem faixa de exclusão.

| Modelo | Aleatória | 20 km | 40 km | 60 km | 80 km |
|---|---|---|---|---|---|
| XGBoost | **0,953 ± 0,001** | 0,504 ± 0,058 | 0,399 ± 0,038 | 0,329 ± 0,025 | 0,308 ± 0,080 |
| Random forest | **0,947 ± 0,001** | 0,485 ± 0,051 | 0,382 ± 0,028 | 0,320 ± 0,023 | 0,307 ± 0,084 |
| Vizinho mais próximo (sem geofísica) | **0,988 ± 0,000** | 0,608 ± 0,039 | 0,516 ± 0,053 | 0,430 ± 0,063 | 0,332 ± 0,040 |

**Ganho ilusório** (aleatória − blocos) do XGBoost: +0,45 (20 km), +0,55 (40 km), +0,62 (60 km), +0,65 (80 km); RF: +0,46 a +0,64. A acurácia balanceada aleatória é 0,96 (XGB) e 0,96 (RF). Na divisão aleatória, o rótulo da célula vizinha, sem nenhuma geofísica, acerta 98,8%: o número mede interpolação entre células a 125 m umas das outras, não a capacidade de mapear uma área nova. Isso também inverte a ordem dos modelos: na aleatória o XGBoost parece quase perfeito, e nos blocos ele fica abaixo da posição sozinha.

## SHAP por classe (etapa 11, fig. 7)
TreeSHAP exato no XGBoost com geofísica, 20 mil células de teste por fold (blocos de 20 km). Participação de cada fonte na soma de |SHAP| da classe: gama 38–72%, magnetometria 16–35%, gravimetria 11–30%. Por escala, a janela de 63 células (7,9 km) concentra 38–53% e a de 5 células só 3–5%: o modelo classifica pelo contexto regional, coerente com rótulos de um mapa 1:1M.

Leitura por classe (canal dominante; + = valor alto favorece a classe):
- **Granitos tipo A:** K (25%, +), eTh (22%, +) e eU (13%, +). É a assinatura dos granitos anorogênicos ricos em feldspato potássico e acessórios com Th e U (suítes Jamon e Velho Guilherme; DallAgnol2005).
- **Grupo Iriri:** eTh (32%, +) com K mais baixo (16%, −). Vulcânicas félsicas com Th alto; o K abaixo do dos granitos separa as duas classes.
- **Formação Sobreiro:** K baixo (22%, −), eTh baixo (17%, −) e ASA alta (22%, +). Andesitos com menos radioelementos e mais magnetita que as vulcânicas félsicas (Fernandes2011).
- **Cobertura siliciclástica:** eU (42%, −) domina. Arenitos quartzosos com U baixo; é a classe mais "gama" de todas (72%).
- **Metassedimentos PP:** ASA (22%, −) e Bouguer (19%, +). Pouca magnetização e densidade alta relativa.
- **Grupo Aquiri:** campo magnético (18%, +) e Bouguer (14%, +; gradiente 7,5%, +). Sequência metavulcanossedimentar com formação ferrífera e máficas: magnetismo e densidade altos. A gravimetria pesa 30% nesta classe, o máximo entre as nove.
- **Supracrustais arqueanas:** eTh baixo (20%, −), K (20%, +) e ASA (16%, −). Th baixo combina com greenstones máficos; o K positivo pode refletir alteração potássica nas faixas (*hipótese*). O sentido negativo da Bouguer e da ASA contraria o esperado para greenstones densos e magnéticos e pede conferência com a largura das faixas, mais finas que a janela de 7,9 km (hipótese 2 de `artigo/CONTEXTO_GEOLOGICO.md`). É a classe de pior F1 (0,28).
- **Embasamento arqueano:** eTh (19%, −), K (18%, −) e eU (15%, +), com Bouguer e gradiente positivos. Classe heterogênea (gnaisses, TTG, granitoides), definida mais pelo que ela não é.
- **Granitoides PP:** K (−) e Bouguer (−) com eTh (+). Intermediária entre o Iriri e os granitos tipo A, o que explica a confusão com o Iriri.

Ressalva: o sentido é uma correlação monotônica entre o valor da célula e o SHAP do atributo (que inclui as janelas); com atributos correlacionados, o SHAP divide o crédito entre eles.

## Domínios do E2 como atributo do E1 (etapa 12, fig. 8)
GMM (K = 7) ajustado só no treino de cada fold; 7 probabilidades acrescentadas às 48 colunas.

| Blocos | XGBoost | XGBoost + domínios GMM | Δ pareado | folds com Δ > 0 |
|---|---|---|---|---|
| 20 km | 0,504 ± 0,058 | 0,507 ± 0,062 | +0,004 | 3/5 |
| 60 km | 0,329 ± 0,025 | 0,336 ± 0,021 | +0,007 | 4/5 |

Ganho pequeno, dentro da variação entre folds. Era o esperado: o GMM é uma função dos mesmos atributos que o XGBoost já usa, então só ajuda se resumir a estrutura de um jeito que as árvores não acham sozinhas. O ganho um pouco maior com 60 km é compatível com os domínios servirem de regularização quando a extrapolação é mais longa, mas não é significativo com 5 folds. Os domínios do E2 valem mais como produto interpretativo do que como atributo.

## Incerteza: ensemble de 5 sementes (etapa 13, fig. 9)
- F1 do ensemble 0,510 ± 0,061 (membros 0,505–0,507; XGBoost único 0,504).
- Desvio entre membros da probabilidade da classe prevista: mediana 0,050, p90 0,128; em 20% das células algum membro discorda do ensemble. Correlação entropia × desvio = 0,73.
- AUROC para separar erros de acertos: entropia 0,72; desvio entre membros 0,70; discordância de voto 0,60.
- O erro sobe de 8% no decil de menor entropia para 69% no de maior.
- **Perto dos contatos:** o erro vai de 26% (a mais de 4 km) para 63% (a menos de 250 m), mas a entropia média só vai de 0,22 para 0,36, e a AUROC da entropia cai de 0,79 para 0,58. A incerteza do modelo subestima o erro junto aos contatos. Parte desse erro é a generalização do mapa 1:1M (contatos com precisão de quilômetros), que nenhum modelo treinado nesses rótulos consegue "saber"; é um ponto para a discussão e para a figura de incerteza do artigo.

## CNN 2D e conjunto CNN + XGBoost (etapa 04c, fig. 8)
Versão reduzida na CPU: janela 63×63 (7,9 km), 9 canais, 30 mil células de treino por fold (o XGBoost usa 100 mil), até 10 épocas com paciência 3, 5 folds de 20 km, 84 min no total.

| Modelo (20 km) | F1 macro | Acurácia balanceada | ECE | Δ pareado vs XGB | folds Δ > 0 |
|---|---|---|---|---|---|
| XGBoost | 0,504 ± 0,058 | 0,511 ± 0,058 | 0,186 | – | – |
| CNN 2D | 0,485 ± 0,044 | 0,523 ± 0,055 | 0,153 | −0,019 | 1/5 |
| **CNN + XGBoost (média)** | **0,539 ± 0,056** | **0,555 ± 0,059** | **0,074** | **+0,035** | **5/5** |

F1 por classe (XGB / CNN / CNN + XGB): Iriri 0,72 / 0,64 / 0,72; Sobreiro 0,59 / 0,55 / 0,61; tipo A 0,65 / 0,53 / 0,64; Granitoides PP **0,36 / 0,45 / 0,45**; Cobertura 0,60 / 0,50 / 0,61; Metassed. 0,44 / 0,33 / 0,44; Embasamento 0,59 / 0,53 / 0,60; Aquiri **0,32 / 0,46 / 0,42**; Supracrustais **0,28 / 0,38 / 0,36**.

Leitura: sozinha, a CNN reduzida fica um pouco abaixo do XGBoost no F1 macro (−0,02; 4 de 5 folds) e um pouco acima na acurácia balanceada. Ela é melhor justamente nas três classes mais difíceis (granitoides PP, Aquiri, supracrustais), que são faixas e corpos com forma e textura, e pior nas classes definidas pelo nível dos radioelementos. Os erros dos dois modelos são diferentes, e a média das probabilidades ganha em todos os folds (+0,035) e fica muito mais bem calibrada (ECE 0,07). Ressalvas: a CNN viu 30% das células de treino do XGBoost e no fold 3 a parada antecipada escolheu a 1ª época (a validação interna, no fold 4, piorou depois). A versão completa (100 mil células, 40 épocas) no Colab deve mudar o número da CNN sozinha; o conjunto é o resultado a reportar.
