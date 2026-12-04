# G2 · HyDE — Experimento pergunta direta × documento hipotético

- **Grupo:** G2 — HyDE (`src/rag_lab/modules/hyde.py`)
- **Autores:** Iara Martins Ferro · Paulo Fernando Mourão Veras Filho · Yasmin Gothë
- **Corpus e gabarito:** reaproveitados do G7 (Diego, Gabriel Alves e João Victor Póvoa),
  `experiments/g7/corpus/` e `experiments/g7/perguntas_gabarito.yaml`, licença
  **CC-BY-4.0**, como fizeram o G6 e o G8. Agradecemos ao G7 pelo material.
- **Resultados e conclusões:** [`analise.md`](analise.md).

## 1. O módulo

O HyDE (*Hypothetical Document Embeddings*) atua na **preparação da consulta**, antes da
recuperação. O módulo pede ao LLM um parágrafo curto que *responderia* à pergunta, limpa
marcadores de lista/negrito, limita o texto a 600 caracteres e grava o resultado em
`attributes.hyde` com o prefixo `DOCUMENTO HIPOTÉTICO:`. O documento **não** entra em
`queries`, `evidence` nem `context`: só o Embedding (G6) o lê, vetoriza sem prefixo de
consulta (ele tem forma de documento) e faz uma busca a mais. Os dois rankings — o da
pergunta e o do documento — são unidos por `add_ranking`, que guarda o **maior cosseno**
de cada trecho. Se o LLM devolver um texto vazio, o módulo falha de forma visível.

- **Entrada:** `payload["question"]`.
- **Saída:** `payload["attributes"]["hyde"]` (texto); uma chamada ao LLM.
- **Ativação:** `modules.hyde: {enabled: true}` (exige `modules.embedding` ativo).

## 2. A pergunta do experimento

> Somar um documento hipotético gerado pelo LLM à busca vetorial coloca os trechos
> essenciais do gabarito mais perto do topo do que buscar só com a pergunta?

| Variante | O que é | YAML |
|---|---|---|
| **B0** | Só a pergunta; `modules.hyde` desligado (bypass no trace) | `configs/b0_pergunta.yaml` |
| **H1** | Pergunta + documento hipotético (HyDE ativo) | `configs/h1_hyde.yaml` |
| **HDOC** | Diagnóstico: só o documento hipotético gerado no H1, sem a pergunta | — (calculado pelo script) |

- **Uma técnica por vez:** os dois YAMLs só diferem em `modules.hyde`; o script verifica.
- **Orquestrador real:** cada pergunta passa por `Pipeline.run`. O script confere no trace
  que o HyDE ficou `bypass` no B0 e `executed` no H1 (ablação).
- **Mesmas condições:** mesmo corpus, mesmas 24 perguntas, mesma ingestão (um esquema
  descartável no banco `rag_g2`), `llama3.2:3b` com temperatura 0, `embeddinggemma:300m`,
  `candidate_k = 12`.
- **Geração desligada:** a resposta final vira stub; mede-se a recuperação.
- **Repetições:** 3 por pergunta, para medir a variabilidade do LLM e a latência.

### Métricas

- **Original — recall@5 por trecho:** fração dos trechos relevantes do gabarito que
  aparecem entre os 5 primeiros. Todos os trechos valem o mesmo e a posição dentro do
  top-5 não importa.
- **Modificada — nDCG@5 graduado:** cada trecho relevante encontrado na posição *p ≤ 5*
  soma `ganho / log2(p + 1)`, com ganho **2** se o gabarito o marca como essencial e
  **1** se complementar; o total é dividido pelo valor do ranking ideal (0 a 1).
- **Apoio:** MRR, hit@1, recall@k e nDCG@k para k = 1, 3, 5, 10, resultados por perfil
  (literal, semântica, composta), score do 1º resultado em perguntas **sem resposta**,
  tempo do módulo HyDE e do Embedding no trace, chamadas aos modelos e fração do top-5
  do H1 que veio do vetor do documento hipotético.
- **Correspondência trecho ↔ gabarito:** mesmo critério do G6/G7/G8 (mesma fonte e texto
  do gabarito contido no chunk, sem acentos/maiúsculas e com espaços normalizados).

## 3. Como rodar

Pré-requisitos: PostgreSQL com pgvector e Ollama com `llama3.2:3b` e
`embeddinggemma:300m`.

```sh
uv sync --frozen --extra dev
ollama pull llama3.2:3b && ollama pull embeddinggemma:300m
uv run python experiments/g2/rodar.py              # 24 perguntas × 3 repetições
uv run python experiments/g2/rodar.py --only L01 S03 --repeats 1   # teste rápido
```

O script usa `DATABASE_URL` (padrão `postgresql://rag:rag@localhost:5432/rag`) e cria o
banco `rag_g2` ao lado dele. No Windows, prefira `127.0.0.1` a `localhost` na URL: a
tentativa de IPv6 antes do IPv4 somava segundos a cada consulta nas nossas medições.

| Opção | Padrão | Para quê |
|---|---|---|
| `--repeats` | 3 | repetições por pergunta |
| `--ks` | 1 3 5 10 | cortes de recall@k e nDCG@k |
| `--only` | todas | ids de perguntas |
| `--b0`, `--h1`, `--gold`, `--corpus`, `--out`, `--database-name` | deste diretório e do G7 | trocar entradas e saída |

**Demonstração no Windows (`demo.ps1`).** Com o Docker Desktop e o Ollama abertos,
`.\experiments\g2\demo.ps1` sobe o PostgreSQL com pgvector no container `rag-g2` (porta
5433, pois a 5432 pode estar ocupada por um PostgreSQL nativo), confere os modelos e roda
S06 e C04 com 1 repetição. `-Completo` roda as 24 perguntas × 3 repetições; `-Perguntas`
e `-Repeticoes` escolhem outras (ex.: `-Perguntas L01 S03 -Repeticoes 2`).

## 4. Saídas

Em `experiments/g2/results/<identificador>/` (fora do Git):

- `tabelas.md`: T1 tabela principal · T2 por corte k · T3 por perfil · T4 score do 1º
  resultado com × sem resposta · T5 custo da preparação · T6 variabilidade entre
  repetições · T7 por pergunta · T8 perguntas em que a métrica modificada muda a leitura.
- `resultado.json`: manifesto (commit, hashes dos YAMLs e do gabarito, digests dos modelos
  no Ollama, plataforma, chamadas aos modelos), resumo e, por pergunta e repetição, o
  documento hipotético gerado e o top-10 de cada variante.

Cópias das rodadas usadas no artigo: [`resultados/`](resultados/) tem a rodada 1
(commit `4e97ff3`) e [`resultados/rodada2/`](resultados/rodada2/) tem a rodada 2
(commit `99bc986`).
