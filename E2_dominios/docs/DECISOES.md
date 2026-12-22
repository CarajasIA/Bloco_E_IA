# Decisões do E2 e o porquê de cada uma

Este arquivo junta, num lugar só, as escolhas que eu fiz no E2 e a justificativa de cada uma. Os números vêm dos testes que estão nos notebooks e em `resultados/tabelas/`.

## 1. Só células com medida direta

Entram só as células por onde a linha de voo passou (cerca de 1 milhão das 4,06 milhões de células da área; 972.427 depois de exigir rótulo e os 8 atributos válidos).

- **Entre as linhas o valor é interpolado.** As linhas estão a 500 m e a grade é de 125 m, então 3 de cada 4 colunas são preenchidas pela interpolação (linear no gama, Akima na magnetometria e na gravimetria). Esse valor é uma média das linhas vizinhas, mais liso que o dado real.
- **Usar as interpoladas inflaria as métricas.** Cerca de 3/4 das amostras seriam cópias suavizadas de 1/4 delas. Os agrupamentos passariam a separar "suave × rugoso" em vez de rochas diferentes, e qualquer métrica ganharia amostras que não são independentes.
- **Comparar interpolação com interpolação.** O contato no mapa geológico também é traçado pelo geólogo entre observações. Com só as medidas, cada amostra é um dado de verdade.
- As células interpoladas continuam servindo para duas coisas: as janelas de contexto (média e desvio em 31 e 63 células) e o desenho dos mapas.

## 2. Grade de 125 m

- As linhas de voo do 1125 estão a 500 m (confirmado na grade: uma coluna medida a cada 4), e as leituras ao longo da linha são bem mais densas que 125 m.
- Com 125 m cada célula ao longo da linha guarda a sua própria medida, e a distância entre linhas fica num número inteiro de células (4), sem corrugação entre linhas.
- É a mesma grade do E1, o que permite comparar E1 e E2 célula a célula.

## 3. Pré-processamento herdado do E1 (Notebook 1 do E1)

| Passo | O que foi feito |
|---|---|
| Picos | Célula > 6 × MAD da mediana dos vizinhos (janela 5 × 5, amplitude mínima de 1 σ) é trocada pela mediana dos vizinhos |
| Extremos | O E1 limita os valores fora de 6 × MAD da mediana global (winsorização). **No gama eu desfaço esse corte** (item 4); na magnetometria, na ASA e na gravimetria ele fica |
| Interpolação | Linear (gama) e Akima (mag e grav) entre linhas, lacuna máxima de 30 células |
| Sinal analítico | `log10(ASA)`, porque a ASA tem cauda muito pesada |
| Bouguer residual | Bouguer − tendência gaussiana de σ = 20 km; a tendência carrega 73% da variância da Bouguer, que é sobretudo posição |
| Padronização | z-score de cada coluna (média e desvio de 200 mil células sorteadas) |

3,4% das células da área tiveram pelo menos um atributo tratado.

## 4. Gama sem o corte dos extremos

O tratamento de anomalias do E1 tem duas etapas: troca os picos isolados (janela 5 × 5) e depois limita os extremos globais em mediana ± 6 × 1,4826 × MAD. No gama esse limite fica em **9,82 ppm no eU e 45,1 ppm no eTh** (no K ele passa do máximo e não corta nada). Isso aparece como um pico no fim do histograma.

- **O corte pega rocha, não ruído.** 75% das células medidas acima do limite do eU e 85% das do eTh estão nos Granitos tipo A, que ocupam 11% da área. Achatar esses valores deixa iguais granitos que são diferentes.
- **O que eu fiz:** onde o E1 só cortou o extremo (`flag = 1`), volta o valor original; onde a célula era pico e extremo (`flag = 3`), entra a mediana da janela 5 × 5 sem o corte. A troca dos picos isolados fica como está.
- Sem o corte, o K-means, o SOM e o GMM ficaram iguais ou melhores (tabela do item 5).

## 5. eU negativo e por que asinh, e não log com piso

- 2,1% das células medidas têm eU ≤ 0 no dado original (mínimo −3,6 ppm); no K são 0,4% depois da suavização e no eTh quase nenhuma. São ruído de contagem quando o eU é baixo, e já estão na grade de 125 m do E1.
- **O log precisa de piso.** Na versão anterior os valores ≤ 0 iam para o percentil 1 do canal suavizado (no eU, 0,001 ppm, ln = −6,9). Cerca de 1,2% das células caíam no piso, longe de todo o resto: esse 1,2% respondia por 53% da variância do ln(eU) e virava um domínio próprio de "eU no piso" (D5 do GMM), que mistura rochas diferentes (no K, 40% Iriri, 19% embasamento, 19% Sobreiro).
- **asinh(x/s) não precisa de piso.** Para valores grandes ele é igual ao log (asinh(x/s) ≈ ln(2x/s)); perto de zero é quase linear e aceita negativos. Assim o ruído perto de zero fica contínuo e não vira um bloco.
- **Escala s:** percentil 1 dos valores positivos medidos de cada canal (K 0,034 %, eU 0,12 ppm, eTh 1,32 ppm). Abaixo de s o asinh é quase linear; acima, é log.
- **Ordem:** desfaz o corte → suaviza (gaussiana de 1 célula) → asinh. Sem piso e sem teto.

Testes (K = 9, 5 sementes; GMM com o melhor de 3 inícios em 50% das células; ARI / estabilidade):

| Variante do gama | K-means | SOM | GMM |
|---|---|---|---|
| ln com piso, com o corte (versão anterior) | 0,151 / 0,99 | 0,166 | 0,188 / 0,57 |
| piso aplicado antes da suavização | 0,146 / 0,86 | 0,171 | 0,194 |
| piso de 0,12 ppm antes da suavização | 0,139 / 0,80 | 0,162 | 0,208 / 0,64 |
| ln sem o corte | 0,149 / 0,83 | 0,171 | 0,177 / 0,51 |
| ln sem o corte, só valores positivos | 0,140 / 0,80 | 0,162 | 0,210 / 0,54 |
| **asinh sem o corte (escolhido)** | **0,153 / 0,996** | **0,179** | **0,204 / 0,63** |

Silhueta e Davies–Bouldin também ficam iguais ou melhores com o asinh (K-means 0,113 / 1,97; SOM 0,122 / 2,23; GMM 0,107 / 2,53). O asinh é o melhor ou empata nos três métodos, e não cria o domínio artificial do piso.

O mesmo gama em asinh entra no E1.

## 6. Suavização gaussiana de 125 m e não clr

Testei 15 formas de o gama entrar (K-means e GMM, K = 9, 3 sementes; tabela em `resultados/tabelas/testes_preprocessamento/`), todas ainda com ln. ARI médio do GMM:

| Variante | ARI GMM | Ganho sobre o deslocado |
|---|---|---|
| **log suavizado** | **0,194** | **0,082** |
| log K, eU, eTh | 0,176 | 0,071 |
| cru (versão anterior) | 0,135 | 0,050 |
| clr + contagem total | 0,147 | 0,065 |
| clr | 0,100 | 0,050 |
| razões em log (Th/K, U/Th) | 0,094 | 0,034 |

- **Por que não clr.** O clr divide cada canal pela média geométrica dos três: tira o **nível total** de radioelementos e deixa só as proporções. Em Carajás o nível total é o que mais separa as rochas (os granitos são altos nos três canais; coberturas e embasamento lixiviado são baixos). O clr puro piorou; com a contagem total ele recupera um pouco, mas fica abaixo do log simples.
- **Por que uma transformação logarítmica (log e depois asinh).** Mantém o nível, comprime a cauda de valores altos e deixa as razões entre canais como diferenças.
- **Por que suavizar 125 m.** Depois do tratamento de picos ainda sobra ruído de contagem: na maioria das células ele é pequeno (mediana abaixo de 3% do valor), mas nas 10% mais ruidosas chega a 34% do valor no K, 23% no eU e 10% no eTh. Uma gaussiana de 1 célula tira esse ruído sem inventar nada entre as linhas (que estão a 4 células). Mais que isso não acrescenta, porque as janelas de 3,9 e 7,9 km já fazem média. Magnetometria e gravimetria têm muito menos ruído e não são suavizadas.
- **Escala robusta × z-score:** praticamente iguais; fica o z-score.

## 7. Sem balanceamento no não supervisionado

Para balancear as classes eu precisaria saber a classe de cada célula, ou seja, usar o mapa geológico. Aí o método deixa de ser não supervisionado. A geologia entra só no notebook 03, como régua. No E1 (supervisionado) o balanceamento existe: pesos de classe no RF e no XGBoost, folds sorteados para equilibrar as classes e calibração depois.

## 8. Contagem total e ar livre: testados, sem ganho

As duas grades existem (`CTCOR` e `FA_ADJ`), mas não entram nos atributos.

- **Contagem total:** repete o que K, eU e eTh já dizem (log + CT: GMM 0,161, abaixo do log suavizado sem CT).
- **Ar livre:** carrega o relevo e foi instável entre sementes (log + ar livre: GMM 0,207 em média, mas com desvio de 0,023, o dobro do log suavizado, e K-means pior, 0,147).

## 9. Atributos de cada método

- **X23** (K-means, GMM, SOM, autoencoder): gama em asinh (célula + média e desvio em 31 e 63 células), `log10(ASA)` (célula + 31 e 63), Bouguer, gradiente da Bouguer e Bouguer residual. Saem as janelas de 5 e 17 células (quase repetem a célula) e o campo magnético (na varredura de 24 conjuntos do E2, tirá-lo deu o melhor posto médio em 8 métricas).
- **X48** (UMAP): os 48 atributos do E1 com o gama trocado pelo asinh.

## 10. Configuração dos métodos

| Método | Configuração final |
|---|---|
| K-means | K = 9, 10 inícios, ajuste em 50% das células |
| GMM | K = 9, covariância cheia, `reg_covar = 0,1`, ajuste em 100% das células, cada rodada = melhor log-verossimilhança de 10 inícios |
| SOM | 5 × 5, 40 épocas, vizinhança de 2,0 a 0,6, cortado em 9 grupos (ligação média) |
| Autoencoder | 23 → 25 → 8 → 25 → 23 (tanh), parada antecipada (até 500 épocas), + GMM (K = 9) no espaço de 8 |
| UMAP | 9 dimensões, 100 vizinhos, `min_dist = 0`, 60 mil células, K-means K = 6, voto dos 24 vizinhos |

K = 9 porque o mapa tem 9 classes (comparação justa). Cada método roda 5 vezes; reporto média ± desvio e mostro a rodada central (a que mais concorda com as outras), nunca a de maior ARI.

## 11. Como eu meço

- **ARI** com o mapa 1:1M nas células medidas (métrica principal).
- **Piso de posição:** K-means só em (x, y). Um método só mostra que a geofísica separa as rochas se passar dele.
- **Modelo nulo:** o mapa de domínios deslocado 20 km nas 8 direções. Ganho = ARI − ARI do deslocado.
- **Estabilidade:** ARI médio entre pares de rodadas.
- **F1 dos contatos:** bordas de domínio a até 1 km (e 1,5 km) de um contato geológico.
- **Silhueta e Davies–Bouldin:** separação dos grupos no espaço dos atributos, sem olhar o mapa.
- **IoU e V-measure:** sobreposição domínio × classe (pareamento húngaro) e homogeneidade/completude.
