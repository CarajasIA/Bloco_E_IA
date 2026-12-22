# Contexto geológico (rascunho para a seção 2 do artigo)

Rascunho para revisão do grupo e do professor. As referências estão em `referencias.bib`; todas tiveram o DOI conferido em 16/12/2026. O que está marcado como **hipótese** é interpretação nossa para a discussão e ainda precisa de apoio na literatura.

## Localização

A área cobre cerca de 63.500 km² entre aproximadamente 53,0° e 51,0° W e 8,1° e 5,5° S (grade de 125 m, SIRGAS 2000 / UTM 22S, origem X0 = 277.875 m, Y0 = 9.102.375 m, 1785 × 2338 células; coordenadas geográficas aproximadas, a recalcular no SIG). Ela fica na porção oeste e sudoeste da Província Carajás e se estende pela região de São Félix do Xingu, Tucumã e Ourilândia do Norte. A Figura 1 do artigo deve mostrar a área sobre os domínios tectônicos da província.

## Arcabouço regional

A Província Carajás é o núcleo arqueano do sudeste do Cráton Amazônico ([Tassinari e Macambira, 1999](https://doi.org/10.18814/epiiugs/1999/v22i3/004); [Santos et al., 2000](https://doi.org/10.1016/S1342-937X(05)70755-3)). Ela costuma ser dividida em dois domínios:

- **Domínio Rio Maria**, ao sul: terreno granito-greenstone mesoarqueano, com greenstone belts (grupos Andorinhas, Tucumã-Gradaús, Sapucaia, entre outros), TTGs, sanukitoides e granitos de cerca de 2,98 a 2,86 Ga ([Oliveira et al., 2009](https://doi.org/10.1016/j.jsames.2008.07.003); [Almeida et al., 2013](https://doi.org/10.1016/j.jsames.2012.10.008)).
- **Domínio Carajás**, ao norte: embasamento mesoarqueano retrabalhado e granitoides neoarqueanos, coberto pelas sequências metavulcanossedimentares neoarqueanas (cerca de 2,76 Ga) do Supergrupo Itacaiúnas, como a Formação Parauapebas e o Grupo Grão Pará ([Feio et al., 2013](https://doi.org/10.1016/j.precamres.2012.04.007)). É o domínio dos depósitos de ferro e IOCG ([Grainger et al., 2008](https://doi.org/10.1016/j.oregeorev.2006.10.010); [Moreto et al., 2015](https://doi.org/10.2113/econgeo.110.3.809)).

No Paleoproterozoico (cerca de 1,88 Ga), a província foi cortada por granitos anorogênicos do tipo A, como as suítes Jamon e Velho Guilherme ([Dall'Agnol et al., 2005](https://doi.org/10.1016/j.lithos.2004.03.058)), e recoberta pelo vulcanismo do evento Uatumã. Na região de São Félix do Xingu, esse vulcanismo inclui a Formação Sobreiro (andesítica, cálcio-alcalina de alto K) e a Formação Santa Rosa e o Grupo Iriri (félsicos) ([Juliani e Fernandes, 2010](https://doi.org/10.1016/j.jvolgeores.2010.01.016); [Fernandes et al., 2011](https://doi.org/10.1016/j.jsames.2011.03.004)). Coberturas siliciclásticas paleoproterozoicas (formações Gorotire, Cubencranquém e Triunfo) completam o quadro.

## As nove classes e o que esperar da geofísica

O agrupamento vem do campo `grupo_lito` do mapa do SGB 1:1.000.000. As siglas indicam a era (A3 mesoarqueano, A4 neoarqueano, PP paleoproterozoico, conforme a legenda do SGB).

| Classe | Unidades do mapa | Resposta esperada | Situação no modelo |
| --- | --- | --- | --- |
| VUL_IRIRI | Grupo Iriri (PP3) | Vulcânicas félsicas: Th e K altos, magnetismo variável | Boa (F1 0,71 a 0,79) |
| VUL_SOBREIRO | Formação Sobreiro (PP3) | Andesitos: radioelementos mais baixos que no Iriri | Média; 20% vai para Iriri |
| GRAN_TIPO_A | Suítes Jamon e Velho Guilherme e corpos tipo A (PP3) | K, Th e U altos; corpos circulares | Boa (F1 0,66 a 0,81) |
| GRANITOIDES_PP | Complexo Bacajaí, Tonalito Rio Dezoito, granitos tipo I (PP2–PP3) | Intermediária | Fraca; vai para Iriri e Sobreiro |
| COB_SILICICLASTICA | Formações Gorotire, Cubencranquém e Triunfo | Radioelementos baixos, magnetismo plano | Boa (F1 0,62 a 0,74) |
| METASSED_PP | Formações Rio Naja e Tocandera | Pouca área (2,2%) | Fraca e instável |
| EMBASAMENTO_ARQ | Complexos Xingu, Arco Verde e Caiamar; suítes Rio Maria, Xinguara, Mogno, Plaquê; ortogranulito Chicrin-Cateté | Heterogênea | Recebe células de várias classes |
| AQUIRI | Grupo Aquiri (A4) | Sequência metavulcanossedimentar | Fraca; 32% vai para o Embasamento |
| SUPRACRUSTAIS_ARQ | Grupos São Félix, São Sebastião, Gradaús, Tucumã-Gradaús, Sapucaia; Formação Parauapebas | Greenstones: magnetismo e densidade altos | A pior; 39% vai para o Embasamento |

Os valores de F1 vêm da validação cruzada em 5 folds da versão anterior do E1 e do hold-out do PDF.

## Hipóteses para a discussão

1. **Sobreiro e Iriri.** As duas unidades pertencem ao mesmo evento vulcânico Uatumã e se interdigitam no campo ([Fernandes et al., 2011](https://doi.org/10.1016/j.jsames.2011.03.004)). A confusão de 20% pode ser em parte geológica e em parte do limite cartográfico na escala 1:1.000.000. *Hipótese.*
2. **Supracrustais e Aquiri dentro do Embasamento.** Greenstone belts e sequências metavulcanossedimentares formam faixas estreitas, muitas vezes mais finas que a janela de contexto de 7,9 km, encaixadas em granito-gnaisse. Isso favorece a classe do entorno. Testar com o F1 por largura do polígono. *Hipótese.*
3. **Erros perto dos contatos.** O acerto cai de 74% a mais de 4 km de um contato para 37% a menos de 250 m. Parte disso é generalização do mapa 1:1.000.000 e não erro do modelo. As áreas de discordância com confiança alta são candidatas a revisão cartográfica, e é esse o produto regional do artigo.
4. **Fontes rasas contra profundas.** No E2, a continuação para cima mostrou que as fontes rasas acompanham a geologia mapeada e as profundas não. Isso combina com um mapa de superfície e é um ponto de discussão, não uma limitação.

## Literatura da pasta para conferir e citar

A pasta `drive-download-20261130T180753Z-1-001` tem PDFs que não foram lidos nesta etapa e devem ser checados para a discussão: o artigo de Oliveira sobre o arcabouço da Província Carajás, "Assinatura magnética da Província Mineral de Carajás", "Decoding the structural architecture of the Northern Copper Belt", o mapa geológico do setor Aquiri e os relatórios finais 1123 e 1125.
