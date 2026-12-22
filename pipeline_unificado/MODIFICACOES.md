# Modificações em relação ao E1 e ao E2, motivos e próximos passos

Documento de trabalho. As seções de referências bibliográficas e de geologia regional serão complementadas depois.

## 1. Modificações e motivos

### 1.1 Um único protocolo para E1 e E2
- **O que mudou.** E1 e E2 viraram um pipeline só (`pipeline/`), com uma configuração (`config.yaml`), uma tabela de resultados (`resultados/tabela_resultados.csv`) e sementes fixas.
- **Por quê.** E1 e E2 usavam células, atributos e partições diferentes, então seus números não eram comparáveis. Um revisor perguntaria qual protocolo vale.

### 1.2 Células: só medida direta, com a opção de incluir interpoladas
- **Mudou.** O padrão é o do E1: só células com medida direta (972.427 de 4.064.898). Com `incluir_interpoladas: true`, as interpoladas entram, como no E2, e a etapa 05 relata o F1 nos dois grupos.
- **Por quê.** 75% da área é interpolada. As células medidas são as que caem sobre as linhas de voo norte–sul (ver `resultados/figuras/fig1_labels_coverage.png`), e as interpoladas ficam entre linhas, a poucas centenas de metros delas. Treinar e testar em valores interpolados mede, em parte, o interpolador e não a geologia, mas a diferença tende a ser pequena. Separar os dois grupos responde com dados.

### 1.3 Atributos iguais no supervisionado e no não supervisionado
- **Mudou.** São 48 colunas: os 8 atributos do E1 (Kperc, eU, eTh, MAGIGRF, log10 ASA, BOUG, GBOUG, BOUGRES σ=20 km) mais a média e o desvio em janelas de 5, 17, 31 e 63 células para Kperc, eU, eTh, MAGIGRF e ASA. O K-means e o GMM usam as mesmas colunas.
- **Por quê.** O E2 usava outra transformação (clr), só o desvio da janela 63 e só a Bouguer. Assim, a diferença entre os métodos se confundia com a diferença entre os atributos.

### 1.4 Validação cruzada espacial em vários tamanhos de bloco
- **Mudou.** O hold-out único do E1 v2 e o 70/15/15 do E2 deram lugar a uma CV com k=5 por blocos de 20, 40, 60 e 80 km. O sorteio dos blocos equilibra as classes (o melhor de 300, critério do E1). A faixa de exclusão é max(4 km, raio da maior janela) = 4 km. Os resultados vêm como média ± desvio entre os folds, com diferenças pareadas por fold.
- **Por quê.** (i) Uma única divisão não dá variância nem permite comparar modelos. (ii) O alcance do variograma (~78 km, E2) é muito maior que 20 km, então blocos de 20 km ainda deixam treino e teste correlacionados. A curva F1 × tamanho do bloco mostra quanto do desempenho vem dessa correlação. (iii) No E2, um único teste com 60 km derrubou o F1 de 0,336 para 0,195. Agora esse efeito é medido em todas as escalas, com repetição.
- **Limitação vista.** Com 60 e 80 km há poucos blocos (20 e 12), e alguns folds ficam sem METASSED_PP e AQUIRI (em 80 km, um fold fica sem 5 classes). O F1 macro desses folds é calculado só sobre as classes presentes, o que é declarado em `03_particao.txt`.

### 1.5 Linhas de base sem geofísica
- **Mudou.** Entraram três modelos no MESMO protocolo: RF só com as coordenadas (x, y); o rótulo da célula de treino mais próxima; e XGBoost com geofísica + (x, y).
- **Por quê.** O mapa 1:1M tem unidades grandes e contínuas, então a posição sozinha já prevê muito. Sem essa linha de base, não se sabe quanto do F1 vem da geofísica. **Foi o resultado mais importante desta rodada** (seção 2).

### 1.6 Ajuste de hiperparâmetros aninhado (etapa 04b)
- **Mudou.** Busca aleatória com 20 configurações para XGBoost (rodadas com parada antecipada, max_depth 3–10, learning_rate 0,02–0,2, subsample, colsample_bytree, min_child_weight, reg_lambda, reg_alpha) e para RF (max_features, min_samples_leaf 1–200, max_depth). Em cada fold externo, a escolha usa só os outros folds: treino interno de 50 mil células e validação interna num fold separado, com faixa de 4 km. A configuração vencedora é retreinada na MESMA amostra de treino do modelo padrão e avaliada no fold externo.
- **Por quê.** No E1, a busca aninhada do XGBoost só rodou em modo de teste (40 árvores, 5 mil células, números inválidos), e RF e CNN nunca foram ajustados. No E2 houve só a curva de folha do RF e a parada antecipada do XGBoost. Era preciso responder com dados à crítica de que os hiperparâmetros foram mal ajustados.
- **CNN.** O código de ajuste está pronto (`carajas/cnn.py`, `carajas/ajuste.py`: taxa de aprendizado, dropout, épocas com parada antecipada numa validação interna por blocos), mas não foi rodado: falta PyTorch no ambiente e o treino pede GPU.

### 1.7 Calibração
- **Mudou.** Calibração isotônica (um contra todos, renormalizada) ajustada num fold interno, com ECE e Brier antes e depois no fold de teste.
- **Por quê.** Os pesos de classe balanceados distorcem as probabilidades. O E1 mediu ECE = 0,148, mas não corrigiu. Um mapa de incerteza só faz sentido com probabilidades calibradas.

### 1.8 Mapa fora do fold e mapa de discordância
- **Mudou.** Cada célula da área é prevista pelo modelo do fold que NÃO a viu (OOF). Saem a entropia normalizada e um mapa de **discordância confiante** (previsto ≠ mapa 1:1M com entropia < 0,35), em GeoTIFF EPSG:31982.
- **Por quê.** No E1, o mapa da área inteira usava um modelo treinado com 80% dos blocos, de modo que parte do mapa era previsão em células de treino. A discordância confiante é o produto geológico útil: são os lugares onde vale a pena revisar o mapa 1:1M em campo.

### 1.9 Modelo nulo do não supervisionado
- **Mudou.** ARI e NMI de K-means e GMM (K=7) agora são comparados (a) com 50 deslocamentos de 20–60 km do mapa de agrupamentos, que preservam a forma e o tamanho dos domínios mas destroem o alinhamento com a geologia, e (b) com o piso de posição do E2 (K-means só em x, y).
- **Por quê.** Qualquer mapa de domínios compactos concorda um pouco com um mapa de polígonos grandes. Sem um modelo nulo, ARI = 0,1 não quer dizer nada.

### 1.10 Figuras para periódico
Rótulos em inglês, eixos UTM em km (SIRGAS 2000 / UTM 22S), barra de escala, seta de norte, paleta Paul Tol *muted* (segura para daltônicos), 300 dpi.

### 1.11 Correções de erros
- **Rótulos:** a re-rasterização do shapefile confere 100% com `rotulos_125m.npz` do E1 (não havia erro, mas agora isso está verificado).
- **Mapa do E1:** ver 1.8.
- **Modelo nulo:** na primeira versão desta etapa, o mapa de rótulos-alvo tinha só as células medidas (ao longo das linhas de voo) e os deslocamentos davam sobreposição pequena e ARI instável. Foi corrigido: o alvo agora é o mapa de rótulos completo, e só valem deslocamentos com sobreposição ≥ 30% das amostras.

### 1.12 Divisão aleatória ao lado da CV espacial (etapa 10)
- **Mudou.** RF, XGBoost e o vizinho mais próximo são avaliados também com divisão aleatória de células, 80/20 estratificada por classe, repetida 5 vezes (StratifiedKFold com k = 5; partição versionada em `resultados/cache/folds_aleatoria.npz`). Treino do mesmo tamanho (100 mil células), mesmos hiperparâmetros, sem faixa de exclusão.
- **Por quê.** O protocolo comum do enunciado exige reportar a divisão aleatória para medir o ganho ilusório. O E1 v2 já tinha uma divisão aleatória, mas fora do protocolo único. Agora o ganho é medido nos mesmos dados e contra todos os tamanhos de bloco (Roberts et al., 2017; Ploton et al., 2020, em `artigo/referencias.bib`).

### 1.13 SHAP por classe (etapa 11)
- **Mudou.** TreeSHAP exato (`pred_contribs` do próprio XGBoost; Lundberg e Lee, 2017) no XGBoost com geofísica, em 20 mil células de TESTE de cada fold de 20 km. Importância = média de |SHAP| da classe c nas células da classe c, somada por atributo (célula + 8 colunas de janela), por escala de janela e por fonte (gama, magnetometria, gravimetria). O sentido vem da correlação de Spearman entre o valor do atributo e o SHAP da classe.
- **Por quê.** O E1 tinha importância por permutação em grupos e SHAP num hold-out; o enunciado pede SHAP por unidade, discutido em termos de mineralogia. Explicar células de teste, e não de treino, evita descrever o que o modelo decorou.

### 1.14 Domínios do E2 como atributo do E1 (etapa 12)
- **Mudou.** Em cada fold, um GMM com K = 7 (o mesmo da etapa 08) é ajustado só nas células de treino; as 7 probabilidades de pertinência entram no XGBoost (modelo XGB_GMM), comparado ao XGBoost sem elas de forma pareada, com blocos de 20 e 60 km.
- **Por quê.** É a troca E2 → E1 prevista no enunciado (11/11). Ajustar o GMM na área inteira vazaria a estrutura do fold de teste para o atributo.

### 1.15 CNN 2D e conjunto CNN + XGBoost (etapa 04c)
- **Mudou.** PyTorch 2.15 (CPU) foi instalado no ambiente `geo`. O código da CNN foi revisto: a grade com borda é montada uma só vez e as janelas saem por `sliding_window_view` (antes, cada lote copiava a grade inteira), e há parâmetros para treino amostrado, número de folds e um corte por tempo. Versão reduzida na CPU: janela 63×63 (7,9 km, a mesma escala da maior janela do XGBoost), 30 mil células de treino, até 10 épocas com paciência 3 na validação interna (fold seguinte), 5 folds de 20 km. O conjunto CNN + XGBoost é a média das probabilidades. A versão completa está pronta para o Colab (`notebooks/colab_cnn_completa.ipynb`).
- **Por quê.** O enunciado do E1 pergunta quanto o deep learning sobre janelas supera o modelo célula a célula sob validação por blocos. Sem rodar a CNN, a pergunta central do E1 ficava sem resposta.

### 1.16 Incerteza por ensemble de sementes (etapa 13)
- **Mudou.** Cinco XGBoost por fold, cada um com outra semente e outra amostra de treino de 100 mil células. Saem o ensemble (modelo XGB_ENS), o desvio entre membros, a discordância de voto, a entropia, a AUROC de cada medida contra o erro e as curvas por decil de entropia e por distância ao contato.
- **Por quê.** O protocolo pede ensembles, MC dropout ou equivalente, além da entropia; o enunciado do bloco E pede a entropia contra o erro perto dos contatos.

### 1.17 Reprodutibilidade
- **Mudou.** `requirements.txt`, `00_executar_tudo.ipynb` (chama `run.py` etapa por etapa e mostra os relatórios), opção `--set` no `run.py` para sobrepor o `config.yaml` sem editá-lo e `resultados/logs/cadeia_blocoE.sh` com a cadeia desta rodada.

## 2. O que os resultados mudam na narrativa (resumo; números em `RESULTADOS.md`)
1. **A posição sozinha supera a geofísica.** Com blocos de 20 km, o rótulo do vizinho mais próximo (F1 0,61) e o RF só com x, y (0,59) ficam acima do XGBoost com geofísica (0,50) em 5 de 5 folds. A vantagem persiste até 60 km.
2. **Geofísica e posição se somam.** XGBoost com geofísica + x, y chega a 0,68 (20 km) e fica acima das duas linhas de base em todas as escalas, também a 80 km (0,44 contra 0,33 do vizinho e 0,31 do XGBoost só com geofísica). Logo, a geofísica traz informação que a posição não tem. A contribuição publicável é **"o quanto a geofísica acrescenta a um prior espacial"**, e não "ML prevê litologia com F1 X".
3. **O F1 cai com o bloco.** O XGBoost passa de 0,50 (20 km) para 0,31 (80 km). Os números do E1 (0,525) e do E2 (0,336) eram otimistas por correlação espacial.
4. **O ajuste de hiperparâmetros não muda o F1.** Com 20 km, Δ = −0,011 ± 0,016 no XGBoost e −0,011 ± 0,024 no RF; com 60 km, +0,002 ± 0,023 e −0,006 ± 0,015 (pareado por fold). Na validação interna, a melhor configuração ficou só ~0,02 acima da mediana das 20. Os hiperparâmetros não são o gargalo. O que o ajuste muda é a calibração: o ECE do XGBoost cai de 0,19 para 0,05, porque o modelo escolhido para no início (50 a 350 rodadas, com taxa de 0,02 a 0,07, contra 300 rodadas com taxa de 0,1 no padrão) e por isso fica menos confiante.
5. **A calibração isotônica funciona.** O ECE cai de 0,23 para 0,05 e o Brier de 0,65 para 0,58, com perda pequena de F1 (−0,013).
6. **No não supervisionado,** K-means e GMM ficam acima do nulo de deslocamento (p = 0,02), mas abaixo do piso de posição (ARI 0,10 contra 0,20). Isso coincide com o item 1.
7. **A divisão aleatória é enganosa.** Com células sorteadas, o XGBoost chega a F1 0,95 e o vizinho mais próximo, sem geofísica, a 0,99; com blocos de 20 km, 0,50 e 0,61. O ganho ilusório (+0,45 a +0,65) é maior que qualquer diferença entre modelos, e é o argumento mais simples para a validação por blocos no artigo.
8. **O SHAP tem leitura geológica.** K e eTh altos definem os granitos tipo A, eTh alto o Iriri, eU baixo a cobertura, ASA alta e radioelementos baixos o Sobreiro, campo magnético e Bouguer altos o Aquiri. A janela de 7,9 km concentra cerca de metade da importância em todas as classes.
9. **Os domínios do E2 quase não acrescentam ao E1** (+0,004 com 20 km e +0,007 com 60 km, pareado, dentro do ruído), e o ensemble de 5 sementes acrescenta +0,006. A incerteza separa erros de acertos (AUROC 0,72), mas subestima o erro junto aos contatos.
10. **A CNN complementa o XGBoost.** Sozinha (versão reduzida) fica em 0,485 contra 0,504, mas acerta mais nas classes difíceis (Aquiri 0,46 contra 0,32; supracrustais 0,38 contra 0,28; granitoides PP 0,45 contra 0,36), e o conjunto CNN + XGBoost chega a 0,539 (+0,035, 5/5 folds, ECE 0,07). Responde à pergunta do E1 assim: o deep learning sobre janelas não supera o modelo célula a célula com contexto, mas acrescenta informação de forma que ele não tem.

## 3. Próximos passos até a publicação

(Os itens 6 e 8 abaixo foram em parte cumpridos nesta rodada: CNN reduzida rodada e SHAP por classe no pipeline. O que falta do enunciado está na seção 4.)
1. **Enquadramento.** Reescrever a pergunta como "quanto a aerogeofísica acrescenta a um mapa geológico regional existente, e onde ela o contradiz com confiança", com o XGBoost geofísica + x, y como modelo principal e as linhas de base como comparação obrigatória.
2. **Teste externo.** Usar a faixa sul do 1125 (~35 mil km², gama + mag, com mapa 1:1M do Pará) e a faixa leste do 1123 (~45 mil km², grav + mag) como regiões nunca vistas, com modelos reduzidos às fontes disponíveis (`resultados/extensao_levantamentos.md`). Para isso é preciso gerar a grade de 125 m dessas faixas com o processamento do Notebook 1 e harmonizar as classes do 1:1M do Pará.
3. **Variograma.** Recalcular o alcance por atributo e por rótulo (indicador) e justificar os tamanhos de bloco. Incluir a curva F1 × bloco como figura central.
4. **Incerteza da comparação.** Repetir a CV com 3 a 5 sementes de sorteio de blocos e relatar intervalos (ou um teste pareado por bloco) para as diferenças entre modelos.
5. **Validação da discordância confiante.** Cruzar as áreas de discordância confiante com mapas em escala maior (1:250k ou 1:100k do SGB, onde houver), ocorrências minerais e afloramentos. É isso que dá valor geológico ao mapa.
6. **CNN.** Instalar PyTorch, rodar a CNN com parada antecipada e ajuste aninhado, e comparar no mesmo protocolo.
7. **Células interpoladas.** Rodar com `incluir_interpoladas: true` e relatar o F1 em medidas × interpoladas (é a lacuna entre E1 e E2).
8. **Agrupamento das classes.** Rever SUPRACRUSTAIS_ARQ, AQUIRI e GRANITOIDES_PP (F1 de 0,28 a 0,36), talvez com agrupamento hierárquico, e discutir a geologia de cada confusão (SHAP por classe já existe no E1).
9. **Texto e dados.** Escrever as seções de área de estudo, geologia regional e dados (levantamentos 1123 e 1125: parâmetros de voo e processamento dos relatórios finais), declarar a disponibilidade de código e dados (o pipeline e o MANIFESTO já permitem isso) e escolher o periódico (por exemplo, Journal of South American Earth Sciences).

## 4. Conferência com o enunciado do bloco E

Conferência item a item com o enunciado (*Trabalho Computacional PPGGF0123 2026.2*: protocolo comum, entregáveis, bloco E, E1 e E2), em 16/12/2026. Status: **feito**, **parcial** ou **falta**. "Pipeline" = `pipeline/run.py`; "referência" = notebooks originais em `referencia/` (fora do protocolo único). Os textos de apoio do artigo estão em `artigo/`: `artigo/CONTEXTO_GEOLOGICO.md` (arcabouço regional, as 9 classes, a resposta geofísica esperada de cada uma e as hipóteses para a discussão), `artigo/DADOS.md` (dados, grade, rótulos e rascunho da declaração de disponibilidade, com itens a completar a partir dos relatórios 1123 e 1125) e `artigo/referencias.bib` (31 entradas com DOI conferido, chaves citadas abaixo entre parênteses).

### 4.1 Protocolo comum (seis componentes)

| # | Exigência | Status | Onde está / o que falta |
|---|---|---|---|
| 1 | Análise exploratória e etapa não supervisionada (estatística descritiva, correlações, PCA ou UMAP, ao menos um agrupamento) | **parcial** | Agrupamento no pipeline: K-means e GMM (K = 7) nos 48 atributos, com ARI/NMI contra o mapa, modelo nulo por deslocamento e piso de posição (etapa 08, `08_nao_supervisionado.txt`). PCA, UMAP, DBSCAN, autoencoder e estatísticas estão na referência (`referencia/E1_v1_5folds/1_nao_supervisionado_carajas.ipynb`, `referencia/E1_relatorios_txt/umap_relatorio.txt`, `referencia/E2_final/E2_nao_supervisionado_final.ipynb`). **Falta** uma etapa curta no pipeline com estatística descritiva, matriz de correlação e PCA/UMAP dos mesmos 48 atributos, para a figura sair do mesmo protocolo. |
| 2 | Baseline clássico: árvore (RF, XGBoost ou LightGBM) + linear ou KNN | **feito** | RF, XGBoost e regressão logística (etapa 04), mais as linhas de base sem geofísica (RF só x, y; vizinho rotulado mais próximo) e XGBoost geofísica + x, y; ajuste aninhado (04b). (Breiman2001, Chen2016, Bergstra2012, Varma2006) |
| 3 | Modelo de deep learning | **parcial** | CNN 2D sobre janelas 63×63, versão reduzida na CPU, nos 5 folds de 20 km (F1 0,485), e conjunto CNN + XGBoost (0,539; etapa 04c, `04c_cnn_20km.txt`, fig. 8). **Falta** a versão completa (100 mil células, 40 épocas, 20 e 60 km) e o ajuste aninhado da CNN no Colab com GPU (`notebooks/colab_cnn_completa.ipynb`, `carajas/ajuste.py`). O E1 sugere U-Net ou ResNet pequena; a rede atual tem 3 blocos convolucionais e pooling global. |
| 4 | Validação honesta por blocos espaciais + resultado com divisão aleatória | **feito** | CV k = 5 por blocos de 20, 40, 60 e 80 km com faixa de 4 km (etapa 03) e divisão aleatória 80/20 estratificada em 5 repetições (etapa 10, `10_aleatoria.txt`, fig. 6). (Roberts2017, Ploton2020, Meyer2021) |
| 5 | XAI (SHAP ou permutação nos tabulares; Grad-CAM, saliência ou gradientes integrados nos de imagem) discutido à luz da física | **parcial** | SHAP por classe, atributo, escala e fonte no XGBoost (etapa 11, `11_shap.txt`, fig. 7) com leitura geológica em `RESULTADOS.md`; permutação em grupos na referência (`referencia/E1_relatorios_txt/importancia_classes_relatorio.txt`). (Lundberg2017) **Falta** Grad-CAM ou gradientes integrados na CNN (pede a CNN completa) e conferir a leitura com a seção de classes de `artigo/CONTEXTO_GEOLOGICO.md`. |
| 6 | Incerteza (ensemble, MC dropout, quantis ou GP) com pelo menos um intervalo ou mapa | **feito** | Mapa de entropia fora do fold (etapa 07, `07_incerteza_XGB_20km.tif`, fig. 4), calibração isotônica (etapa 06, fig. 5; Guo2017) e ensemble de 5 sementes com desvio entre membros, AUROC contra o erro e curvas por distância ao contato (etapa 13, `13_incerteza.txt`, fig. 9). |

### 4.2 Combinações do bloco e entregáveis

| Exigência | Status | Onde está / o que falta |
|---|---|---|
| Mesmo recorte, mesma grade e mesmas métricas no bloco | **parcial** | Grade de 125 m, EPSG:31982, área = contorno do mapa 1:1M (`artigo/DADOS.md`, `dados/MANIFESTO.csv`); F1 macro e acurácia balanceada em todas as etapas. **Falta** confirmar com o E3 (Marcelo) que a grade e o polígono são os mesmos (troca de 04/11). |
| Partições de treino, validação e teste versionadas | **parcial** | Partições determinísticas (semente 42) em `resultados/cache/folds_{20,40,60,80}km.npz` (fold de cada célula e de cada amostra) e `folds_aleatoria.npz`; descritas em `03_particao.txt`. **Falta** tirá-las do cache (que pode ser apagado), gravar uma versão leve (CSV ou GeoTIFF de folds por bloco, com SHA-256 no `MANIFESTO.csv`) e versioná-la no repositório. |
| Repositório GitHub com notebooks reprodutíveis, `requirements.txt` e README | **parcial** | `README.md`, `requirements.txt`, `00_executar_tudo.ipynb` e `notebooks/colab_cnn_completa.ipynb` feitos. **Falta** criar o repositório no GitHub (a pasta não tem remoto) e decidir o que sobe: o código e os documentos sim; `dados/grade_recorte/` (centenas de MB) e `resultados/cache/` melhor no Zenodo, como prevê a declaração de disponibilidade em `artigo/DADOS.md`. |
| Relatório de 8 a 12 páginas, em inglês, LaTeX (modelo SEG ou Elsevier), com figuras e tabelas prontas para o artigo | **falta** | Figuras em inglês e 300 dpi prontas (`resultados/figuras/fig1` a `fig9`); tabela única em `resultados/tabela_resultados.csv`; rascunhos em português de geologia e dados (`artigo/CONTEXTO_GEOLOGICO.md`, `artigo/DADOS.md`) e bibliografia (`artigo/referencias.bib`). **Falta** o texto em inglês no modelo Elsevier (elsarticle) ou SEG. Referências a acrescentar ao `.bib` (com DOI conferido): Kohonen (1990), Bonvalot et al. (2012), Ferreira da Silva et al. (2025), Lakshminarayanan et al. (2017, ensembles profundos), Ronneberger et al. (2015) ou He et al. (2016) se a CNN virar U-Net ou ResNet. |
| Apresentação oral de 15 min | **falta** | Fora desta pasta. As figuras 2, 4, 6, 7 e 9 contam a história principal. |

### 4.3 E1 · Mapeamento litológico preditivo

| Exigência do E1 | Status | Onde está / o que falta |
|---|---|---|
| RF e XGBoost sobre K, eTh, eU, contagem total, campo anômalo, ASA e tilt | **feito, com desvio declarado** | Etapa 04. Entram K, eU, eTh, campo anômalo (MAGIGRF), log10 ASA e três canais de gravimetria; contagem total (CTCOR) e tilt saíram no E1 v2 (tilt com importância nula, `referencia/E1_relatorios_txt/importancia_classes_relatorio.txt`; Miller1994, Roest1992). Declarar no texto. |
| CNN 2D sobre patches multicanal (U-Net ou ResNet pequena) | **parcial** | Ver 4.1, item 3. |
| PCA dos canais e UMAP (quais unidades se confundem) | **parcial** | Só na referência (`umap_relatorio.txt`, notebook 1 do E1 v1). Ver 4.1, item 1. |
| SHAP por unidade, discutido em termos de mineralogia | **feito** | Etapa 11 e o parágrafo de leitura em `RESULTADOS.md`; comparar com a tabela "resposta esperada" de `artigo/CONTEXTO_GEOLOGICO.md`. |
| Entropia como mapa de incerteza, com destaque para os contatos | **feito** | Fig. 4 (mapa) e etapa 13 (entropia, desvio entre membros e erro por faixa de distância ao contato; fig. 9b). |
| CV por blocos contra divisão aleatória; F1 macro e acurácia balanceada | **feito** | Etapas 03, 05 e 10; fig. 2 e fig. 6. |
| Referências (Costa et al., 2019; Miller e Singh, 1994; Lundberg e Lee, 2017) | **feito** | Costa2019, Miller1994 e Lundberg2017 em `artigo/referencias.bib`. |

### 4.4 E2 · Domínios não supervisionados

| Exigência do E2 | Status | Onde está / o que falta |
|---|---|---|
| K-means, GMM e SOM com agrupamento hierárquico dos nós, contra agrupamento no espaço latente de um autoencoder convolucional; clr nos canais gama | **parcial** | K-means e GMM no pipeline (etapa 08, sem clr, nos 48 atributos comuns). SOM + hierárquico, autoencoder e clr em `referencia/E2_final/E2_nao_supervisionado_final.ipynb` (Aitchison1982). **Falta** levar SOM e autoencoder para o pipeline (ou declarar que ficam no notebook do E2) e testar a variante com clr no mesmo modelo nulo. |
| Grupos como atributo extra no classificador do E1 | **feito** | Etapa 12 (`12_dominios_e2.txt`, fig. 8): GMM ajustado só no treino de cada fold. |
| Grupos rotulados com poucos pontos de controle | **parcial** | Só em `referencia/E2_final/E2_supervisionado_final.ipynb`. **Falta** no pipeline, com os mesmos folds espaciais. |
| Classificador substituto explicado por SHAP para descrever cada grupo | **parcial** | Só na referência (E2 final). |
| Probabilidade de pertinência do GMM e estabilidade entre sementes | **parcial** | As probabilidades entram como atributo (etapa 12); estabilidade entre sementes só na referência. **Falta** ARI entre sementes e o mapa de pertinência máxima no pipeline. |
| ARI e NMI contra o mapa geológico | **feito** | Etapa 08, com modelo nulo e piso de posição (Hubert1985). |
| Com e sem gravimetria (WGM2012) e com e sem continuação para cima | **parcial** | Na referência (E2 final), com a Bouguer do levantamento 1123. A gravimetria do pipeline é a aerogravimetria 1123, não o WGM2012; declarar ou acrescentar o WGM2012. **Falta** repetir no pipeline. |
| Extensão: GMM como petrofísica numa inversão conjunta | **falta** (opcional) | — |
| Referências (Ferreira da Silva et al., 2025; Kohonen, 1990; Bonvalot et al., 2012) | **falta** | Não estão em `artigo/referencias.bib`. |

### 4.5 O que os três trabalhos reportam do mesmo jeito (seção "Como os três trabalhos viram um artigo")

| Item | Status | Onde está / o que falta |
|---|---|---|
| Teste fora da distribuição: blocos não vistos (E1) | **feito** | Curva F1 × bloco até 80 km (fig. 2), maior que o alcance do variograma (~78 km). |
| Estabilidade dos domínios entre subáreas (E2) | **falta** no pipeline | — |
| Incerteza calibrada: entropia contra erro (E1) | **feito** | Etapas 06 e 13 (fig. 5 e fig. 9). |
| Probabilidade de pertinência (E2) | **parcial** | Ver 4.4. |
| XAI com leitura física: SHAP por canal (E1); atributos que definem cada domínio (E2) | **feito** (E1); **parcial** (E2) | Etapa 11; E2 na referência. |
| Troca E1 → E3 (25/11): unidades mais prováveis e faixas de resistividade | **falta** nesta pasta | As unidades e as probabilidades estão no mapa OOF (`07_mapa_XGB_20km.tif`, `07_incerteza_XGB_20km.tif`); as faixas de resistividade são do E3. |
| Figura integrada (E2 → E1 → E3) | **falta** | Depende do E3. |
