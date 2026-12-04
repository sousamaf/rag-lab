# G6 · Embedding — Experimento baseline × prefixo de consulta

- **Grupo:** G6 — Embedding (`src/rag_lab/modules/embedding.py`)
- **Autores:** Filipe · Gabriela · Higor
- **Corpus e gabarito:** reaproveitados do G7 (Diego, Gabriel Alves e João Victor Póvoa), `experiments/g7/corpus/` e `experiments/g7/perguntas_gabarito.yaml`, licença **CC-BY-4.0**. Agradecemos ao G7 pelo material.

## 1. A técnica

O modelo de embedding do projeto, `embeddinggemma:300m`, foi treinado com **instruções diferentes para consultas e para documentos** (busca assimétrica). O model card recomenda o prefixo `task: search result | query: ` para perguntas e `title: none | text: ` para documentos. O `rag-lab` vetorizava a pergunta sem prefixo nenhum.

O G6 adicionou ao módulo Embedding o **prefixo de consulta configurável**:

```yaml
embedding:
  query_prefix: "task: search result | query: "
```

- Aplicado **só às perguntas**, dentro do `embedding.py`. O documento hipotético do HyDE (G2) não recebe o prefixo.
- Os vetores dos trechos não mudam: a `embedding_key` é a mesma e **não é preciso reingerir**.
- Sem a seção (ou com o prefixo vazio), o comportamento é **idêntico ao original**.
- Telemetria em `attributes.embedding`: prefixo usado, consulta dupla, quantidade de consultas e de textos vetorizados.

### Consulta dupla (opcional)

```yaml
embedding:
  query_prefix: "task: search result | query: "
  dual_query: true
```

Cada pergunta é vetorizada **com e sem prefixo** (no mesmo lote, uma chamada ao modelo) e a busca usa a **média normalizada dos dois vetores**. Como os trechos são comparados por cosseno, isso equivale a ordenar pela média dos dois cossenos: o score continua na escala original, compatível com o Hybrid do G7. Custa uma vetorização a mais por pergunta e nenhuma busca extra. Exige `query_prefix`.

## 2. Desenho experimental

| Variante | O que é | Onde roda |
|---|---|---|
| **B0** | Baseline: Embedding original, sem prefixo (`configs/b0_baseline.yaml`) | módulo |
| **M1** | Técnica do G6: prefixo de consulta (`configs/m1_query_prefix.yaml`) | módulo |
| **M1qa** | M1 com o prompt de pergunta-resposta (`task: question answering \| query: `, `configs/m1qa_qa_prefix.yaml`) | módulo (só YAML) |
| **M3** | Consulta dupla: média dos vetores com e sem prefixo (`configs/m3_dual_query.yaml`) | módulo |
| **M2** | Extra: M1 + trechos reindexados com o prefixo de documento | só no script |

- **O M2 não entra no RAG:** exigiria mudar a ingestão, que é compartilhada por todos os grupos. Ele serve para medir quanto se ganharia aplicando o prefixo dos dois lados.
- **Constantes:** modelo `embeddinggemma:300m` (768 dimensões), `candidate_k: 12`, `max_sentence_chars: 1000`, corpus e gabarito. B0, M1, M1qa e M3 diferem **só** pela seção `embedding:` (o script verifica isso).
- **Só o recuperador:** o script chama o módulo Embedding direto, sem gerar resposta com o LLM. O resultado mede a técnica isoladamente e é determinístico.
- **Banco dedicado:** `rag_g6`, criado quando necessário na mesma instância do PostgreSQL. Cada execução cria e usa um esquema próprio. Os trechos de outras rodadas ficam fora das buscas.
- **Ingestão** com `tagging_method: terms`, para não chamar o LLM.

### Parâmetro variado e métricas

- **`top_k` = 1, 3, 5, 10.** O módulo devolve `candidate_k = 12` candidatos e o pipeline entrega os `top_k` primeiros ao LLM, então avaliar o ranking cortado em cada `k` equivale a rodar com cada `top_k`.
- **recall@k (trechos):** fração dos trechos relevantes do gabarito que aparecem entre os k primeiros (métrica original).
- **R_pos@k (métrica modificada):** recall ponderado pela posição. Cada trecho relevante na posição r ≤ k vale 1/log₂(r + 1), e a soma é dividida pelo melhor valor possível para a pergunta (equivale ao nDCG@k com relevância binária). Vai de 0 a 1 e, ao contrário do recall@k, distingue um trecho na 1ª posição de um na k-ésima. A ordem importa porque o pipeline numera as fontes pelo ranking e corta o contexto pelo fim.
- **MRR:** média de 1/posição do primeiro trecho relevante (0 se não aparece entre os 12).
- **hit@1:** o 1º resultado é relevante?
- **Por perfil:** literal, semântica e composta (6 perguntas cada).
- **Perguntas sem resposta** (6): ficam fora das médias de recuperação. Compara-se o score do 1º resultado com o das perguntas com resposta.
- **Latência:** mediana do tempo do módulo por consulta (`--repeats`, padrão 3), depois de uma chamada de aquecimento do modelo.
- **Correspondência trecho ↔ gabarito:** mesmo critério do G7. O chunk precisa ser da mesma fonte e conter o texto do gabarito, comparando sem acentos, sem diferença de maiúsculas e com espaços normalizados.

## 3. Como rodar

Pré-requisitos: PostgreSQL com pgvector e Ollama com o modelo baixado (`ollama pull embeddinggemma:300m`).

### Com Docker Compose (Mac, Linux e Windows com Docker)

```sh
docker compose up -d --wait
docker compose build app          # inclui o código atual do módulo na imagem
docker compose run --rm -v "${PWD}/experiments:/app/experiments" app python experiments/g6/rodar.py
```

No PowerShell, `${PWD}` funciona igual. O container já recebe `DATABASE_URL` e `OLLAMA_BASE_URL` do Compose.

### Nativo (uv)

```sh
uv run python experiments/g6/rodar.py
```

Usa `DATABASE_URL` do `.env` (padrão `postgresql://rag:rag@localhost:5432/rag`) e `OLLAMA_BASE_URL`. O script usa a mesma instância do PostgreSQL com um banco dedicado, que deve ser diferente daquele em `DATABASE_URL`. Se o usuário não puder criar o banco `rag_g6`, peça que ele seja criado com a extensão `vector` no esquema `public` e com permissão para o usuário criar esquemas.

### Ingestão e novas execuções

Ao iniciar uma rodada, o script ingere o corpus uma vez para B0, M1, M1qa e M3. Essas variantes, os cortes por `top_k` e as repetições de latência usam os mesmos trechos indexados. O M2 vetoriza os trechos mais uma vez porque altera o texto enviado ao modelo. Use `--skip-m2` para dispensar essa etapa.

Ao terminar, o script remove o esquema da rodada, inclusive quando ocorre uma falha tratada pelo Python. Uma nova execução começa com um esquema vazio e ingere novamente o corpus escolhido. Assim, trocar `--corpus` ou rodar o script outra vez dispensa limpeza manual.

### Opções

| Opção | Padrão | Para quê |
|---|---|---|
| `--ks 1 3 5 10` | 1 3 5 10 | valores de `top_k` (máximo = `candidate_k`) |
| `--repeats 3` | 3 | repetições para medir latência |
| `--skip-m2` | — | não roda o M2 |
| `--skip-extras` | — | não roda M1qa e M3 |
| `--database-name rag_g6` | `rag_g6` | banco dedicado que recebe os esquemas temporários das rodadas |
| `--b0`, `--m1`, `--gold`, `--corpus`, `--out` | arquivos deste diretório e do G7 | trocar entradas e saída |

## 4. Saídas

Em `experiments/g6/results/<identificador-da-rodada>/` (fora do Git):

- `tabelas.md`: tabelas prontas para o artigo:
  - **T1** recall@k por `top_k` (com Δ em relação ao B0);
  - **T1b** R_pos@k por `top_k` (métrica modificada, com Δ em relação ao B0);
  - **T2** MRR e hit@1;
  - **T3** por perfil;
  - **T4** score do 1º resultado com × sem resposta;
  - **T5** latência;
  - **T6** posição do 1º trecho relevante em cada pergunta.
- `resultado.json`: manifesto (commit, modelo e digest no Ollama, hash do gabarito, hardware, tempos de ingestão), resumo e o ranking de cada pergunta em cada variante.

## 5. Ativando a técnica no RAG

Para usar o prefixo no sistema completo, acrescente ao seu YAML (ex.: `config/lab.local.yaml`):

```yaml
embedding:
  query_prefix: "task: search result | query: "
```

e reinicie a CLI/API. Não é preciso reingerir. O prefixo é específico do EmbeddingGemma. Ao trocar de modelo de embedding, confira a recomendação do novo modelo (vários não usam prefixo).

## 6. Limitações

- O gabarito do G7 consta como `pendente_validacao_humana` no próprio arquivo. O hash registrado no manifesto identifica a versão usada.
- Corpus pequeno (12 documentos, 24 perguntas) e fictício: mostra a tendência, não generaliza para qualquer base.
- A correspondência por texto exige que o trecho do gabarito caiba inteiro num chunk.
- O embedding é determinístico: repetir a rodada só muda a latência, não as métricas de recuperação.
- O M2 mostra o potencial do prefixo de documento, mas aplicá-lo no RAG exigiria mudar a ingestão de todos os grupos e reingerir as bases.

## Referências

- Model card do EmbeddingGemma (prefixos): https://ai.google.dev/gemma/docs/embeddinggemma/model_card
- Hugging Face — EmbeddingGemma: https://huggingface.co/blog/embeddinggemma
- `experiments/g7/README.md` (corpus e gabarito)
