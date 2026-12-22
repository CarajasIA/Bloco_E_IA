# Dados do trabalho

Este arquivo descreve os dados para a seção de dados do artigo e para a declaração de disponibilidade. Itens marcados como **completar** precisam vir dos relatórios finais dos levantamentos, que estão na pasta.

## Geofísica

| Dado | Fonte | Canais usados | Cobertura |
| --- | --- | --- | --- |
| Gamaespectrometria e magnetometria | Levantamento aerogeofísico 1125 (SGB-CPRM) | K (%), eU, eTh (ppm), contagem total; campo magnético anômalo (MAGIGRF) e amplitude do sinal analítico | cerca de 24,9% das células com medida direta (o resto é interpolado entre as linhas de voo) |
| Gravimetria | Levantamento aerogravimétrico 1123 (SGB-CPRM) | Anomalia Bouguer, gradiente da Bouguer, Bouguer residual (regional gaussiano de 20 km removido) | cerca de 4,2% da caixa com medida direta |

Completar: ano, empresa executora, direção e espaçamento das linhas de voo e de controle, altura de voo, método de nivelamento. Os dados brutos (.XYZ, cerca de 10 GB) estão em `programa_v8.zip/entradas/`.

## Grade

- 125 m, SIRGAS 2000 / UTM 22S (EPSG:31982), origem X0 = 277.875 m e Y0 = 9.102.375 m, 1785 × 2338 células.
- Área de estudo = contorno de `geologia_1M_recortada.shp`: 4.064.898 células (cerca de 63.500 km²). Esse é o número de referência; o E2 relatava 4.049.788 células válidas porque exigia todos os atributos finitos.
- Interpolação das linhas de voo: linear no gama e Akima na magnetometria e na gravimetria, com lacuna máxima de 30 células.

## Rótulos

- Mapa geológico do SGB, escala 1:1.000.000, agrupado em 9 classes pelo campo `grupo_lito` (ver `CONTEXTO_GEOLOGICO.md`). A classe OUTRAS (Suíte Cateté e aluviões, 0,5% da área) fica fora.
- Células rotuladas com medida direta e gravimetria válida: 972.427. São as células de treino e teste do protocolo principal.
- Limite conhecido: a escala do mapa é muito mais grosseira que a grade. O artigo deve relatar o F1 por distância ao contato.

## Disponibilidade (rascunho para o artigo)

Os dados aerogeofísicos e o mapa geológico são públicos e podem ser obtidos no GeoSGB (https://geosgb.sgb.gov.br). O código do pipeline e as grades processadas serão depositados num repositório público com DOI (Zenodo) no momento da submissão.
