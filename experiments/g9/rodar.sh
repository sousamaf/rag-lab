#!/usr/bin/env bash
# G9 · Sentence Window. Use na raiz do repositório, com Docker e Ollama.
#   bash experiments/g9/rodar.sh 1 principal
#   bash experiments/g9/rodar.sh 3
set -euo pipefail

REPS="${1:-1}"
PARTE="${2:-tudo}"
RESULTS="data/results/g9"
CORPUS_APP="/tmp/g9-corpus"

if [[ ! "$REPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "O número de rodadas deve ser um inteiro positivo." >&2
  exit 1
fi

# Cada fase usa uma segmentação; trocar a segmentação exige reingerir o corpus.
FASE_V2=()
case "$PARTE" in
  principal) FASE_V1=(g9-desligado g9-referencia g9-mesclagem g9-mesclagem-reposicao) ;;
  raio) FASE_V1=(g9-raio0 g9-mesclagem g9-raio2 g9-raio3) ;;
  segmentacao) FASE_V1=(g9-mesclagem); FASE_V2=(g9-segmentacao g9-paragrafo) ;;
  tudo)
    FASE_V1=(
      g9-desligado g9-referencia g9-mesclagem g9-mesclagem-reposicao
      g9-raio0 g9-raio2 g9-raio3
    )
    FASE_V2=(g9-segmentacao g9-paragrafo)
    ;;
  *) echo "Parte desconhecida: $PARTE (use principal, raio, segmentacao ou tudo)" >&2; exit 1 ;;
esac

mkdir -p "$RESULTS"
OUT=$(mktemp -d "$RESULTS/run-XXXXXXXX")
PROJECT="ragg9-$(basename "$OUT" | tr '[:upper:]' '[:lower:]')"

compose() {
  API_PORT=0 RAG_CONFIG=./config/g9-referencia.yaml docker compose -p "$PROJECT" "$@"
}

cleanup() {
  compose down --volumes --rmi local >&2
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Execução: $OUT"
mkdir "$OUT/corpus"
cp experiments/g9/corpus/*.md "$OUT/corpus/"
cp experiments/g9/perguntas_gabarito.yaml "$OUT/"
uv run python - "$OUT/perguntas_gabarito.yaml" > "$OUT/perguntas.tsv" <<'PYTHON'
import sys
from pathlib import Path

import yaml

gabarito = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
for item in gabarito["perguntas"]:
    pergunta = " ".join(item["pergunta"].split())
    print(item["id"] + "\t" + pergunta)
PYTHON

# O projeto, o volume do PostgreSQL e o corpus no contêiner são exclusivos da execução.
compose up --build -d --wait
compose cp "$OUT/corpus" "app:$CORPUS_APP"

{
  echo "data_utc: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "commit: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "alteracoes_nao_commitadas: $(git status --porcelain -- src config experiments/g9 | wc -l)"
  echo "parte: $PARTE"
  echo "rodadas: $REPS"
  if command -v lscpu >/dev/null && command -v free >/dev/null; then
    echo "cpu: $(LC_ALL=C lscpu | sed -n 's/^Model name: *//p' | head -1)"
    echo "memoria: $(free -h | awk '/^Mem/ {print $2}')"
  else
    echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m)"
    echo "memoria_bytes: $(sysctl -n hw.memsize 2>/dev/null || echo indisponível)"
  fi
  echo "modelos_ollama:"
  ollama list 2>/dev/null | sed 's/^/  /' || echo "  (ollama list indisponível)"
} > "$OUT/condicoes.txt"

rodar_fase() {
  local ingest_cfg="$1" cfg id pergunta r
  shift
  echo "== Ingerindo o corpus com $ingest_cfg"
  compose exec -T app rag-lab --config "config/$ingest_cfg.yaml" ingest "$CORPUS_APP" \
    | tee "$OUT/ingestao-$ingest_cfg.json"
  for cfg in "$@"; do
    cp "config/$cfg.yaml" "$OUT/$cfg.yaml"
    mkdir "$OUT/$cfg"
    while IFS=$'\t' read -r id pergunta; do
      for ((r=1; r<=REPS; r++)); do
        echo "[$cfg] $id rodada $r"
        compose exec -T app rag-lab --config "config/$cfg.yaml" query "$pergunta" \
          < /dev/null > "$OUT/$cfg/$id-r$r.json"
      done
    done < "$OUT/perguntas.tsv"
  done
}

rodar_fase g9-referencia "${FASE_V1[@]}"
if [[ "${FASE_V2[0]:-}" ]]; then
  rodar_fase g9-segmentacao "${FASE_V2[@]}"
fi

touch "$OUT/.complete"
echo "Pronto. Agora: uv run python experiments/g9/avaliar.py $OUT"
