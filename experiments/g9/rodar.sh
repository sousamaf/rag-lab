#!/usr/bin/env bash
# G9 · Sentence Window: roda as perguntas do gabarito nas duas configurações.
# Uso (na raiz do repositório, com o Compose no ar e o corpus já ingerido):
#   bash experiments/g9/rodar.sh          # 1 rodada por pergunta
#   bash experiments/g9/rodar.sh 3        # 3 rodadas, para ver a variação do LLM
set -euo pipefail

REPS="${1:-1}"
OUT="data/results/g9"
CONFIGS=(g9-referencia g9-mesclagem)

mkdir -p "$OUT"

# Condições de execução pedidas pelo protocolo (nunca o .env).
{
  echo "data: $(date --iso-8601=seconds)"
  echo "commit: $(git rev-parse HEAD)"
  echo "alteracoes_nao_commitadas: $(git status --porcelain -- src config | wc -l)"
  echo "cpu: $(lscpu | sed -n 's/^Nome do modelo: *//p;s/^Model name: *//p' | head -1)"
  echo "memoria: $(free -h | awk '/^Mem/ {print $2}')"
  echo "modelos_ollama:"
  ollama list | sed 's/^/  /'
} > "$OUT/condicoes.txt"
for cfg in "${CONFIGS[@]}"; do
  cp "config/$cfg.yaml" "$OUT/$cfg.yaml"
done

# Lista "id<TAB>pergunta" a partir do gabarito.
mapfile -t PERGUNTAS < <(uv run python -c '
import yaml
for q in yaml.safe_load(open("experiments/g9/perguntas_gabarito.yaml"))["perguntas"]:
    print(q["id"] + "\t" + q["pergunta"])
')

for cfg in "${CONFIGS[@]}"; do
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

echo "Pronto. Agora: uv run python experiments/g9/avaliar.py"
