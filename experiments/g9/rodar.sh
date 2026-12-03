#!/usr/bin/env bash
# G9 · Sentence Window: ingere o corpus e roda as perguntas do gabarito em cada configuração.
#
# Uso, na raiz do repositório, com Ollama e o Compose no ar:
#   docker compose up --build -d --wait      # reconstrói: a imagem precisa dos YAMLs g9-*
#   bash experiments/g9/rodar.sh             # tudo, 1 rodada por pergunta
#   bash experiments/g9/rodar.sh 3           # tudo, 3 rodadas (variação do LLM)
#   bash experiments/g9/rodar.sh 1 principal # só a comparação principal (referência x mesclagem)
#   bash experiments/g9/rodar.sh 1 raio      # só a variação de raio (0, 1, 2, 3)
#   bash experiments/g9/rodar.sh 1 segmentacao
# Depois: uv run python experiments/g9/avaliar.py
set -euo pipefail

REPS="${1:-1}"
PARTE="${2:-tudo}"
OUT="data/results/g9"
CORPUS_HOST="data/documents/g9"     # pasta montada no container (somente leitura)
CORPUS_APP="data/documents/g9"

# Cada fase usa uma segmentação; trocar a segmentação exige reingerir o corpus.
FASE_V1=()
FASE_V2=()
case "$PARTE" in
  principal) FASE_V1=(g9-referencia g9-mesclagem) ;;
  raio) FASE_V1=(g9-raio0 g9-mesclagem g9-raio2 g9-raio3) ;;
  segmentacao) FASE_V1=(g9-mesclagem); FASE_V2=(g9-segmentacao g9-paragrafo) ;;
  tudo)
    FASE_V1=(g9-referencia g9-mesclagem g9-raio0 g9-raio2 g9-raio3)
    FASE_V2=(g9-segmentacao g9-paragrafo)
    ;;
  *) echo "Parte desconhecida: $PARTE (use principal, raio, segmentacao ou tudo)" >&2; exit 1 ;;
esac

psql_app() {
  docker compose exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -Atc "$0"' "$1"
}

# 1. Pré-condições ----------------------------------------------------------------
if ! docker compose exec -T app test -f config/g9-paragrafo.yaml; then
  echo "A imagem não tem os YAMLs do G9. Rode: docker compose up --build -d --wait" >&2
  exit 1
fi
OUTROS=$(psql_app "SELECT DISTINCT source FROM rag_chunks" 2>/dev/null \
  | grep -vxF -f <(ls experiments/g9/corpus) || true)
if [ -n "$OUTROS" ]; then
  echo "A base tem documentos fora do corpus do G9 e eles entrariam na busca:" >&2
  echo "$OUTROS" | sed 's/^/  /' >&2
  echo "Use um banco só para o experimento (ou apague esses documentos) e rode de novo." >&2
  exit 1
fi

mkdir -p "$OUT" "$CORPUS_HOST"
cp experiments/g9/corpus/*.md "$CORPUS_HOST/"

# 2. Condições de execução pedidas pelo protocolo (nunca o .env) --------------------
{
  echo "data: $(date --iso-8601=seconds)"
  echo "commit: $(git rev-parse HEAD)"
  echo "branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "alteracoes_nao_commitadas: $(git status --porcelain -- src config | wc -l)"
  echo "parte: $PARTE"
  echo "rodadas: $REPS"
  echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Nome do modelo: *//p;s/^Model name: *//p' | head -1)"
  echo "memoria: $(free -h 2>/dev/null | awk '/^Mem/ {print $2}')"
  echo "modelos_ollama:"
  ollama list 2>/dev/null | sed 's/^/  /' || echo "  (ollama list indisponível)"
} > "$OUT/condicoes.txt"

# 3. Execução --------------------------------------------------------------------
mapfile -t PERGUNTAS < <(uv run python -c '
import yaml
for q in yaml.safe_load(open("experiments/g9/perguntas_gabarito.yaml", encoding="utf-8"))["perguntas"]:
    print(q["id"] + "\t" + q["pergunta"])
')

rodar_fase() {
  local ingest_cfg="$1"; shift
  echo "== Ingerindo o corpus com $ingest_cfg"
  docker compose exec -T app rag-lab --config "config/$ingest_cfg.yaml" ingest "$CORPUS_APP" \
    | tee "$OUT/ingestao-$ingest_cfg.json"
  for cfg in "$@"; do
    cp "config/$cfg.yaml" "$OUT/$cfg.yaml"
    mkdir -p "$OUT/$cfg"
    for linha in "${PERGUNTAS[@]}"; do
      id="${linha%%$'\t'*}"
      pergunta="${linha#*$'\t'}"
      for r in $(seq 1 "$REPS"); do
        echo "[$cfg] $id rodada $r"
        docker compose exec -T app rag-lab --config "config/$cfg.yaml" \
          query "$pergunta" > "$OUT/$cfg/$id-r$r.json"
      done
    done
  done
}

[ ${#FASE_V1[@]} -gt 0 ] && rodar_fase g9-referencia "${FASE_V1[@]}"
[ ${#FASE_V2[@]} -gt 0 ] && rodar_fase g9-segmentacao "${FASE_V2[@]}"

echo "Pronto. Agora: uv run python experiments/g9/avaliar.py"
