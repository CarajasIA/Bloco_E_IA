# E3 — Situação final e resultados principais

Os resultados de Carajás são **sintéticos**: os dados MT reais da área não foram disponibilizados. A validação em dado real (pedida no roteiro) foi feita com 9 estações MT de banda larga do levantamento Georgina, da Geoscience Australia (notebook 09). Erros = RMSE mediano de log₁₀ ρ acima da DOI.

## Situação das tarefas do roteiro

| # | Tarefa | Situação | Onde |
|---|---|---|---|
| 1–7 | Forward MT validado, famílias sintéticas, ruído, grade, datasets e OOD, inversão Occam + DOI | feito | notebook 01 |
| 8–9 | Baselines clássicos, MLP e CNN 1D | feito | notebook 02 |
| 10 | Física na perda (recursão de Wait em PyTorch) e rede híbrida | feito | notebooks 03 e 08 |
| 11 | Rede como modelo inicial e de referência da inversão | feito | notebook 05 |
| 12 | Divisão aleatória × OOD | feito | notebooks 02 e 03 |
| 13 | PCA das curvas (checagem de distribuição) | feito (parte sintética) | notebook 05 |
| 14 | XAI (gradientes integrados × jacobiano físico) | feito | notebook 04 |
| 15 | Incerteza (ensemble, ensemble profundo, MC dropout), equivalência h/ρ, recalibração por profundidade | feito | notebooks 04, 05 e 08 |
| 16 | Métricas finais | feito | notebooks 03, 07 e 08 |
| 17 | Família Carajás a partir da tabela do E1 | feito (faixas de ρ: 7 de 9 são hipótese) | notebook 06 |
| 18–19 | Validação em dado real | feito com MT real australiano (Georgina, Geoscience Australia, 9 estações de banda larga), no lugar da linha AusAEM (TEM) | notebook 09 |
| 20 | Figura integrada E1–E2–E3 | feito | notebook 06 |
| 21 | Repositório, artigo (pt), relatório em inglês, apresentações | feito | `docs/` |
| extra | Robustez à tabela (B, C, D, E), deslocamento estático, alarme χ², limiar da DOI | feito | notebooks 07 e 08 |

## Números principais

| Resultado | Valor |
|---|---|
| Forward SimPEG × recursão de Wait | diferença máx. 6,5·10⁻¹⁶ |
| Duelo em 30 sondagens (prior genérico) | CNN + física 0,18 × inversão 0,31 (melhor em 24/30) |
| χ² mediano: CNN → CNN + física | 1,55 → 1,15 (piso 1,13) |
| Cobertura 95 %: ensemble / MC dropout / ensemble profundo | 63 % / 79 % / 97 % |
| Ensemble profundo + física | erro 0,274, cobertura 97 %, χ² < 2 em 62 % (47 % sem física) |
| Híbrida → híbrida + h | 0,417 → 0,291 (CNN simples: 0,255) |
| XAI: correlação com o jacobiano | 0,77 (rede treinada) × 0,26 (controle) |
| Ajuste fino Carajás (CNN + física) | 0,167 → 0,098 |
| Tabelas A / B (ρ÷3) / C (ρ×3) / D (sem condutores) / E (condutor novo) | 0,098 / 0,104 / 0,111 / 0,080 / 0,117 |
| Alarme χ² (limiar 1,66) nas tabelas A a E | 5,7 / 7,5 / 13,3 / 1,7 / 20,0 % |
| Deslocamento estático ×0,5 / ×2 (30 sondagens) | inversão 0,35 / 0,33 · rede 0,31 / 0,30 |
| Seção de 80 km: alarmes | 2 de 81 (erro 0,35 com alarme × 0,05 sem) |
| Dado real (Georgina, 9 estações): PCA | 7 dentro da distribuição; marcadas GB06 (mais 3D) e GB09 (mais ruidosa) |
| Dado real: χ² mediano | inversão 0,98 (7 de 9 ≤ 2) · CNN 17,3 · CNN + física 9,8 · ensemble + física 11,3 (nenhuma ≤ 2) · rede → inversão 0,86 (7 de 9) |
| Dado real: prior ampliado até 10⁵ Ω·m | CNN + física 8,9 · ensemble 10,3: não fecha a diferença |
| Dado real: modelos de 5 camadas ajustados diretamente | χ² ≤ 1 em 7 de 9 estações |

## Limitações

Carajás: 1D, só Zxy, ruído branco com σ conhecido; dado real: só uma linha de 9 estações, fora de Carajás, com piso de erro de 5 % e impedância do determinante; faixas de resistividade de Carajás em grande parte hipotéticas; DOI por sensibilidade satura na base da grade nas colunas resistivas; o χ² não detecta deslocamento estático nem modelos equivalentes; o limiar do alarme é específico de cada rede.
