#!/bin/bash
# ──────────────────────────────────────────────────────────────────────
# rodar_tudo.sh · RODA OS CINCO MÉTODOS EM PARALELO
# Uso (da pasta do repositório, com o ambiente ativo e depois do notebook 01):
#     bash scripts/rodar_tudo.sh
# Os logs ficam em resultados/logs/. Se parar no meio, rode de novo: as sementes prontas são puladas.
# No meu notebook (16 threads, 15 GB) tudo leva ~35 min; o UMAP é o mais lento (~7 min por semente).
# ──────────────────────────────────────────────────────────────────────
cd "$(dirname "$0")/.." || exit 1
L=resultados/logs; mkdir -p "$L"
S=scripts/rodar_dominios.py
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4   # 4 filas × 4 threads
python "$S" km  > "$L/km.txt"  2>&1
python "$S" som > "$L/som.txt" 2>&1 &
python "$S" gmm $(seq -s, 0 24)  > "$L/gmm_a.txt" 2>&1 &
python "$S" gmm $(seq -s, 25 49) > "$L/gmm_b.txt" 2>&1 &
python "$S" ae   > "$L/ae.txt"   2>&1 &
python "$S" umap > "$L/umap.txt" 2>&1 &
wait
echo fim
