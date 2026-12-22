# Dados de entrada

Para rodar, coloque nesta pasta os cinco arquivos abaixo, que saem do Notebook 1 do E1 (`programa_v8.zip`, pasta `grade_recorte/`).

| Arquivo | Tamanho | SHA-256 | Conteúdo |
|---|---|---|---|
| `area_estudo.npz` | 23,6 kB | `65348d0fd16c40f0091e421f819faad90efb431ff69d24fc3c01493b26b69f14` | máscara da área (interseção dos levantamentos 1123 e 1125 com o mapa 1:1M), origem e tamanho da grade |
| `atributos_125m.npz` | 150,1 MB | `8850a636d8c4b38fee1b3947b2b9ca888f71a19732a465a3eab2f8f748864f2f` | as mesmas grades antes do tratamento de anomalias (usada para desfazer o corte de extremos do gama) |
| `atributos_tratados_125m.npz` | 149,9 MB | `8ce6e2f3f8b9671e1386aaddc7759241224dd60351655bf6bb3cdf784e3c875d` | grades de 125 m com picos tratados (K, eU, eTh, CTCOR, campo magnético, ASA, Bouguer, ar livre, gradiente), máscara `medido` e marcas do tratamento |
| `bouguer_residual_125m.npz` | 56,3 MB | `e826d7418b9ea804e38509bea66faadcd5faae7ddac367aedf3a6f9a41ca7edd` | Bouguer residual (tendência gaussiana de σ = 10 e 20 km) |
| `rotulos_125m.npz` | 89,1 kB | `d47ecef00962a57e7708234d5d50b0b09b38f8f596767995e86c496f5623aaaf` | mapa geológico 1:1M (SGB) rasterizado nas 9 classes (centro da célula) |

Para conferir:

```bash
sha256sum dados/*.npz
```

Outra pasta: `export E2_DADOS=/caminho/para/os/npz` antes de abrir o Jupyter.

**Origem dos dados brutos:** Levantamentos aerogeofísicos 1123 (gravimetria e magnetometria) e 1125 (gamaespectrometria e magnetometria) do Serviço Geológico do Brasil (SGB/CPRM), e mapa geológico do Brasil ao milionésimo (SGB). Grade em SIRGAS 2000 / UTM 22S (EPSG:31982).
