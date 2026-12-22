# E1 — Situação final e resultados principais

Os rótulos vêm do mapa geológico 1:1.000.000 do SGB (nove classes) e os atributos, dos levantamentos aerogeofísicos 1125 (gamaespectrometria e magnetometria) e 1123 (gravimetria), numa grade de 125 m. F1 macro medido em regiões nunca vistas (blocos espaciais), salvo indicação.

## Situação dos itens do plano

| Item do plano | Situação | Onde |
|---|---|---|
| ML clássico: RF e XGBoost sobre os atributos geofísicos | feito | `notebooks/supervisionado_carajas_v1` (etapas 3, 5 e 6) e `v2` (etapas 2, 3 e 4) |
| Deep learning: CNN 2D sobre janelas multicanal | feito | `supervisionado_carajas_v1` (etapas 8, 9 e 17) e `v2` (etapas 7 e 8) |
| Não supervisionado: PCA, UMAP, K-means, GMM, DBSCAN e autoencoder | feito | `nao_supervisionado_carajas_v1` e `v2` (etapas 5 a 10) |
| XAI: SHAP por unidade litológica | feito | `supervisionado_carajas_v2` (etapas 2 e 6); permutação por classe na v1 (etapa 10) |
| Incerteza: entropia das probabilidades, com destaque para os contatos | feito | `supervisionado_carajas_v1` (etapa 11) e `v2` (etapa 5) |
| Validação por blocos espaciais contra divisão aleatória; F1 macro e acurácia balanceada | feito | `supervisionado_carajas_v1` (5 dobras) e `v2` (hold-out 80%/20%) |
| Troca E1 → E3: lista das unidades mais prováveis | feito | `etapa5_unidades_provaveis.csv`, gerado na etapa 5 do `supervisionado_carajas_v2` (por bloco de 10 km) |
| Troca E2 → E1: domínios do GMM como atributo extra | testada pelo E2 | não melhorou o F1 do E1; aqui foram testados o latente do autoencoder e as PCs do Notebook 1 (v1, etapa 13) |
| Repositório, relatório e apresentação | feito | este repositório; `docs/relatorio_programas_E1.pdf` |

## Números principais

| Resultado | Valor |
|---|---|
| RF só com o valor da célula, divisão aleatória (NB2 v2) | 0,906 |
| RF só com o valor da célula, teste por blocos (NB2 v2) | 0,385 |
| XGBoost com contexto espacial (NB2 v2, hold-out) | 0,525 |
| Ganho do contexto no F1 macro (RF; XGBoost) | +0,120; +0,165 |
| Conjunto CNN (média de 3 sementes) + XGBoost (NB2 v2, hold-out; IC 95%) | 0,579 (0,504–0,669) |
| Mesmo tipo de conjunto, média das 5 dobras (NB2 v1) | 0,546 ± 0,031 |
| Atributos tratados contra brutos (NB2 v2) | 0,525 contra 0,511 (empate) |
| Entropia como detector de erro (AUROC; NB2 v2 e NB2 v1) | 0,776; 0,719 |
| Erro do XGBoost a menos de 250 m de um contato; a mais de 4 km (NB2 v1) | 65%; 30% |
| Classes melhor e pior previstas (NB2 v2, conjunto) | `VUL_IRIRI` 0,815; `SUPRACRUSTAIS_ARQ` 0,290 |

Quase todo o ganho vem do contexto espacial (janelas de até 7,9 km). A divisão aleatória infla o resultado (0,906 contra 0,385), por isso a validação por blocos é a que vale.

## Limitações

- Os rótulos são do mapa 1:1.000.000, que já é generalizado e limita o acerto possível.
- Os hiperparâmetros e as janelas foram escolhidos na mesma região em que se testou.
- A CNN foi treinada por 12 épocas, sem parada antecipada; na etapa 7 do NB2 v2 usa 100.000 células de treino (`N_TREINO_CNN`) e, na etapa 8, todo o treino 80%.

As tabelas completas estão em `resultados/tabelas/` e as figuras, em `resultados/figuras/`. A discussão está em `docs/relatorio_programas_E1.pdf`.
