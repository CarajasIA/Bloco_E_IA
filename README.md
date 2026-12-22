# Bloco E3 — Inversão MT 1D com aprendizado profundo guiado pela física (Carajás)

Repositório final do bloco E3 do grupo E. Reúne os códigos, os notebooks executados, as tabelas e as figuras do trabalho, do modelo direto MT até a integração com os blocos E1 (unidades prováveis) e E2 (domínios aerogeofísicos).

**Aviso importante.** Não houve dado MT real de Carajás: os dados não foram disponibilizados. Os resultados de Carajás são **sintéticos**. A validação em dado real foi feita com 9 estações MT públicas do levantamento Georgina, da Geoscience Australia (notebook 09; os arquivos EDI devem ser colocados em `dados/mt_real_georgina/`, ver "Dados" abaixo). A família "Carajás" usa a tabela de unidades do E1 com faixas de resistividade e espessura tiradas da literatura e de hipóteses geológicas (`dados/unidades_E1.csv`, coluna `fonte`). O leitor de dado de campo (`src/real_mt.py`) foi usado no notebook 09.

## Estrutura

```
src/          módulos Python usados pelos notebooks
notebooks/    notebooks 01–09, executados (com saídas)
dados/        NÃO versionado (ver "Dados" abaixo)
resultados/   tabelas (csv) e figuras (png) finais
parte_I/      análise aerogeofísica (gama + mag + grav): EDA, K-means/GMM, DBSCAN, PCA
docs/         relatório completo (PDF, formato ABNT) e fontes LaTeX; artigo em português (PDF e Word); relatório em inglês (PDF e Word)
```

## Módulos (`src/`)

| arquivo | o que faz |
|---|---|
| `mtutil.py` | sistema MT (30 frequências, 0,1 Hz a 10 kHz), grade de 40 células, gerador de modelos, ruído (5 %, até 10 % na banda morta de 1 Hz), atributos de entrada |
| `waitt.py` | recursão de Wait em PyTorch (modelo direto diferenciável, usado na perda física e no χ²) |
| `e3inv.py` | inversão Occam com SimPEG (`Simulation1DRecursive`), início pela rede (rede → inversão) e DOI (sensibilidade ≥ 10 % e Bostick) |
| `distribuicao.py` | checagem de distribuição por PCA (marca curvas fora do treino) |
| `carajas.py` | prior geológico a partir da tabela do E1, geração da família Carajás e ajuste fino |
| `real_mt.py` | leitura e preparo de dado MT real (arquivos EDI) para as redes; usado no notebook 09 |
| `figura_integrada.py` | figura do bloco E: mapa E1, domínios E2, seção E3 com σ, profundidade linear |
| `figuras_artigo_profundidade_linear.py` | figuras 6 e 11 do artigo em profundidade linear |

## Notebooks (ordem de execução)

1. `01_forward_dados_inversao` — modelo direto, validação analítica, conjuntos de dados, inversão de referência.
2. `02_baselines_redes` — semi-espaço, MLP, CNN 1D e outras arquiteturas.
3. `03_hibrida_fisica_na_perda` — rede híbrida (h + d) e física na perda (λ = 0,03).
4. `04_incerteza_xai` — ensemble, ensemble profundo (NLL), MC dropout, calibração, AUROC, gradientes integrados × jacobiano.
5. `05_rede_inversao_pca_equivalencia` — rede → inversão, checagem PCA, equivalência h/ρ.
6. `06_carajas_e1_e2` — família Carajás, ajuste fino, seção de 80 km e figura integrada.
7. `07_robustez_alarme` — tabelas B (ρ ÷ 3) e C (ρ × 3), alarme χ².
8. `08_etapa_final` — variantes finais (híbrida com h, ensemble profundo com física), recalibração por profundidade, robustez estrutural, deslocamento estático, limiar da DOI e alarme χ² na seção.
9. `09_validacao_real_georgina` — dado MT real australiano: controle de qualidade, redes genéricas retreinadas na banda 0,01–300 Hz, PCA, inversão, rede → inversão, χ², prior ampliado e ajuste por camadas.

Cada notebook lê o que os anteriores gravaram (`cache0X/`). Os caminhos no topo de cada notebook apontam para as pastas de trabalho originais (`/mnt/user-data/outputs/E3_MT_0X`): ajuste `BASE`, `B5`… para a sua cópia.

## Como rodar

```bash
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
jupyter lab notebooks/
```

Tempo aproximado em CPU (2 núcleos): 01–02 ~30 min; 03–04 ~1 h cada; 06–08 ~1 h cada. Sem GPU.

## Resultados principais

Ver `resultados/tabelas/` e o artigo em `docs/`. Resumo em `RESULTADOS.md`.

## Dados (não versionados)

Os arquivos de dados não estão neste repositório, por tamanho e por direitos de uso. Para rodar os notebooks, crie a pasta `dados/` com:

- `dados/mt_real_georgina/GB01.edi` … `GB09.edi`: estações MT públicas do levantamento Georgina, Geoscience Australia (portal de dados da GA, licença CC BY 4.0).
- `dados/unidades_E1.csv` e `dados/linha_perfil.csv`: tabela de unidades e linha do perfil produzidas pelo bloco E1 (a mesma informação aparece em `resultados/tabelas/`).
- Produtos do E1 (`programa_v8/`) e do E2 (`entregas_E2_nao_supervisionado/`), lidos pelo notebook 06: solicitar aos autores desses blocos.
- Os conjuntos sintéticos (`cache0*/`, `data_mt*/`) são regenerados pelos próprios notebooks (sementes fixas).
