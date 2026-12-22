# Bloco E1 — Mapeamento litológico preditivo em Carajás com aerogeofísica

Programas e relatório do trabalho E1 da disciplina PPGGF0123 (2026.2), Faculdade de Geofísica, Instituto de Geociências, Universidade Federal do Pará.
Autor: Gabriel Pinto Santos.

O trabalho prevê, para cada célula de 125 m da Província Mineral de Carajás (PA), a unidade litológica do mapa geológico 1:1.000.000 do SGB usando apenas dados aerogeofísicos (gamaespectrometria e magnetometria do levantamento 1125 e gravimetria do levantamento 1123), e mede o acerto em regiões novas com validação por blocos espaciais.

## Resultado principal

O Random Forest que usa só o valor da célula obtém F1 macro de 0,385 no teste por blocos. O conjunto formado por uma CNN (média de três sementes) e o XGBoost chega a 0,546 ± 0,031 nas cinco dobras espaciais do notebook supervisionado v1 e a 0,579 no hold-out 80%/20% do notebook supervisionado v2. Quase todo o ganho vem do contexto espacial (janelas de até 7,9 km). Os detalhes estão em `docs/relatorio_programas_E1.pdf` e o resumo, em `RESULTADOS.md`.

## Conteúdo

```
E1/
├── notebooks/
│   ├── nao_supervisionado_carajas_v1.ipynb     Notebook 1, versão 1
│   ├── nao_supervisionado_carajas_v2.ipynb     Notebook 1, versão 2
│   ├── supervisionado_carajas_v1.ipynb         Notebook 2, versão 1 (5 dobras espaciais)
│   └── supervisionado_carajas_v2.ipynb         Notebook 2, versão 2 (hold-out 80%/20%)
├── scripts/
│   ├── analise_inicial.py                      auditoria da integração magnetometria × gamaespectrometria
│   ├── confirmar_crs.py                        confirma o sistema de coordenadas (SIRGAS 2000 / UTM 22S)
│   └── anterior/pipeline_carajas.py            programa único anterior (19/11), substituído pelos notebooks
├── resultados/
│   ├── tabelas/                                tabelas finais do relatório (csv)
│   └── figuras/                                figuras finais do relatório (png)
├── docs/
│   ├── relatorio_programas_E1.pdf              relatório completo dos programas (formato ABNT)
│   └── levantamentos/
│       ├── levantamento_SGB-1123_Relatorio_parte1_pag1-170.pdf    relatório do levantamento aerogravimétrico Carajás (SGB/CPRM, 2015), páginas 1 a 170
│       ├── levantamento_SGB-1123_Relatorio_parte2_pag171-245.pdf  idem, páginas 171 a 245 (dividido por causa do limite de 25 MB do envio pelo navegador)
│       └── levantamento_SGB-1125_Relatorio.pdf   relatório do projeto aerogeofísico Oeste do Carajás (SGB/CPRM, 2015)
├── RESULTADOS.md                               situação dos itens do plano e números principais
├── requirements.txt
└── .gitignore
```

O Notebook 1 é o não supervisionado (grade comum, atributos, análise exploratória, PCA, agrupamentos, autoencoder e UMAP). O Notebook 2 é o supervisionado (rótulos, Random Forest, XGBoost, CNN, validação espacial, incerteza e explicabilidade). A versão 1 usa validação cruzada em cinco dobras espaciais; a versão 2 usa um único conjunto de teste espacial de 20% da área, com tratamento de valores anômalos, medição da relevância dos dados, SHAP por classe e calibração.

## Dados (não versionados)

Os dados brutos e o mapa geológico são pesados e pertencem às instituições que os distribuem, por isso não estão no repositório. Para rodar, crie dentro da pasta `E1/` (ao lado de `notebooks/` e `scripts/`):

| Pasta | Conteúdo |
|---|---|
| `entradas/` | arquivos XYZ de gamaespectrometria, magnetometria e gravimetria (`1125_GamaLine.XYZ`, `1125_MagLine.XYZ` e a gravimetria do levantamento 1123) |
| `geologia/` | `geologia_1M_recortada.shp` (com `.dbf`, `.shx` e `.prj`) |

`grade_recorte/` e `resultados_recorte/` são criadas pelos próprios notebooks. Os notebooks aceitam o Jupyter aberto em `E1/` ou em `E1/notebooks/` (a variável `BASE`, na célula 3, aponta para `E1/` nos dois casos), e os scripts procuram as pastas de dados em `E1/`. Os relatórios dos levantamentos, em `docs/levantamentos/`, descrevem a aquisição e o processamento desses dados.

## Como rodar

1. Instale as bibliotecas: `pip install -r requirements.txt`.
2. Coloque os dados conforme a seção acima e abra o Jupyter ou o VS Code na pasta `E1/` (ou em `E1/notebooks/`).
3. Rode `scripts/analise_inicial.py` (auditoria, grava em `resultados/auditoria/`) e `scripts/confirmar_crs.py` (CRS), se quiser repetir essas verificações.
4. Rode o Notebook 1 inteiro (v1 ou v2). Ele grava `grade_recorte/` e `resultados_recorte/`.
5. Rode o Notebook 2 da mesma versão, que lê as saídas do Notebook 1.

Os notebooks `nao_supervisionado_carajas_v1`, `nao_supervisionado_carajas_v2` e `supervisionado_carajas_v1` estão salvos com as saídas da execução. O `supervisionado_carajas_v2` está sem saídas e gera os resultados ao ser executado.
