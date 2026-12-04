# G8 · Reranking — Experimento sem reranking × lexical × cross-encoder

- **Grupo:** G8 — Reranking (`src/rag_lab/modules/reranking.py`)
- **Autores:** João Vitor Araújo · Rafael Diniz · Victor
- **Corpus e gabarito:** reaproveitados do G7 (Diego, Gabriel Alves e João Victor Póvoa), `experiments/g7/corpus/` e `experiments/g7/perguntas_gabarito.yaml`, licença **CC-BY-4.0**, como fez o G6. Agradecemos ao G7 pelo material.
- **Resultados e conclusões:** [`analise.md`](analise.md).

## 1. A pergunta do experimento

O reranking é uma segunda passagem sobre os candidatos que a busca já trouxe: ele dá uma nova nota a cada trecho e reordena a lista antes do corte em `top_k`. O experimento responde a três perguntas:

1. O cross-encoder põe o trecho certo mais perto do topo do que a busca sozinha?
2. E do que o reranking lexical, a referência original do laboratório?
3. Quanto isso custa em tempo, e até onde o reranking pode ajudar se a busca não trouxe o trecho?

## 2. Desenho experimental

| Variante | O que é | YAML |
|---|---|---|
| **B0** | Só a busca; `modules.reranking` desligado (bypass no trace) | `configs/b0_sem_reranking.yaml` |
| **R1** | Reranking `lexical`: fração das palavras da pergunta presentes no trecho | `configs/r1_lexical.yaml` |
| **R2** | Reranking `cross_encoder` (técnica do G8), modelo `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `configs/r2_cross_encoder.yaml` |

- **Uma técnica por vez:** os três YAMLs são idênticos, exceto pela seção `reranking:` e pelo switch `modules.reranking`. O script verifica isso antes de rodar.
- **Orquestrador real:** cada pergunta passa por `Pipeline.run`, com o mesmo round-trip JSON, validação do envelope e trace do RAG. O script confere no trace que o reranking ficou `bypass` no B0 e `executed` em R1 e R2 (ablação).
- **Sem LLM:** a geração é trocada por um stub. O reranking só decide quais trechos entram no `top_k` e em que ordem; o experimento mede isso de forma determinística e sem depender do Ollama.
- **Primeira etapa:** BM25 e TF-IDF, um de cada vez (`--retrievers`). Ambos rodam sem modelo de embedding, então a ingestão também não chama modelo nenhum (`tagging_method: terms`).
- **Tamanho da lista (`--pools`):** `candidate_k` = 6, 12 (principal, o padrão do laboratório) e 24. Mostra o teto do reranking: ele só reordena o que recebeu.
- **Corte em `top_k`:** o script entrega ao orquestrador `top_k = candidate_k` e um orçamento de contexto folgado, para receber a lista inteira na ordem final. Cortar essa lista em k equivale a rodar com `top_k = k`.
- **Banco dedicado:** `rag_g8`, criado se necessário na mesma instância do PostgreSQL. Cada rodada usa um esquema próprio, removido ao final.

### Métricas

- **recall@k (trechos):** fração dos trechos relevantes do gabarito entre os k primeiros, para k = 1, 3, 5 e 10.
- **recall@k ponderado por posição (`recall_pos@k`), a métrica modificada:** ver a seção abaixo.
- **recall@k (documentos):** fração dos documentos relevantes entre os k primeiros. Separa "achou o documento" de "achou o trecho".
- **cobertura:** fração dos trechos relevantes em qualquer posição da lista de candidatos. É o máximo que um reranking consegue.
- **MRR** e **hit@1:** 1/posição do primeiro trecho relevante e se ele está em 1º.
- **Por perfil:** literal, semântica e composta (6 perguntas cada).
- **Sem resposta (6 perguntas):** ficam fora das médias de recuperação. Compara-se a nota do 1º resultado com a das perguntas com resposta, para ver se ela ajudaria o sistema a admitir que não sabe.
- **Latência:** mediana, por pergunta, do tempo do módulo de reranking no trace (`--repeats`, padrão 3), depois de carregar o modelo uma vez. A carga é registrada à parte.
- **Pioras:** perguntas em que o reranking empurrou o 1º trecho relevante para baixo.
- **Correspondência trecho ↔ gabarito:** mesmo critério do G6 e do G7. O chunk precisa ser da mesma fonte e conter o texto do gabarito, sem acentos, sem diferença de maiúsculas e com espaços normalizados.

### Métrica original × métrica modificada

**Métrica original: recall@5 por trecho.** Ela mede quantos trechos relevantes do gabarito chegam ao top 5, que é o que o LLM recebe. Todo trecho relevante entre os 5 primeiros vale 1, esteja ele em 1º ou em 5º.

**O que ela não capta no caso do G8.** O reranking não traz trechos novos, só **reordena** os que a busca trouxe. Quando ele leva o trecho certo do 4º para o 1º lugar, o recall@5 não muda, porque o trecho já estava no top 5. A métrica é cega justamente ao efeito principal da técnica. A ordem importa no pipeline: o contexto é montado na ordem da lista, o orçamento `max_context_chars` corta primeiro os últimos trechos, a citação `[1]` aponta para o 1º, e os LLMs aproveitam pior a informação que fica no meio de um contexto longo (Liu et al., 2024, *Lost in the Middle*).

**Modificação: recall@5 ponderado por posição (`recall_pos@5`).** Um trecho relevante na posição p ≤ 5 deixa de valer 1 e passa a valer `1 / log2(p + 1)`: 1,00 em 1º, 0,63 em 2º, 0,50 em 3º, 0,43 em 4º e 0,39 em 5º. Fora do top 5, vale 0. Para que o máximo continue sendo 1, a soma é dividida pelo melhor valor possível, com os n trechos relevantes da pergunta nas n primeiras posições:

```
recall_pos@k = Σ 1/log2(p + 1), para os relevantes com p ≤ k
               ───────────────────────────────────────────
               Σ 1/log2(i + 1), para i = 1..n
```

- Com peso 1 em todas as posições, a fórmula volta a ser o recall@k original (`uniform_weight`, coberto pelos testes).
- O desconto logarítmico é o mesmo do nDCG. Ele foi escolhido por cair rápido nas primeiras posições e devagar depois, sem zerar o 5º lugar, que ainda chega ao LLM.
- A métrica continua sendo uma métrica de recall: um trecho fora do top 5 vale 0 nas duas.

O script calcula as duas métricas para todas as variantes e gera a T9 (médias) e a T10 (perguntas em que as duas métricas leem de forma diferente a comparação entre B0 e R2).

## 3. Como rodar

Pré-requisitos: PostgreSQL com pgvector e o extra do G8 instalado (o Ollama **não** é necessário).

```sh
uv sync --frozen --extra dev --extra rerank   # instala sentence-transformers e PyTorch
uv run python experiments/g8/rodar.py
```

O script usa `DATABASE_URL` do ambiente (padrão `postgresql://rag:rag@localhost:5432/rag`) e cria o banco `rag_g8` ao lado dele. Se o usuário não puder criar bancos, peça que `rag_g8` seja criado com a extensão `vector` no esquema `public`. No primeiro uso, o modelo (cerca de 470 MB) é baixado do Hugging Face.

> ⚠️ Depois do experimento, um `uv sync --frozen --extra dev` sem `--extra rerank` remove o PyTorch. Veja `docs/g8-reranking.md`.

### Opções

| Opção | Padrão | Para quê |
|---|---|---|
| `--retrievers bm25 tfidf` | bm25 tfidf | busca da primeira etapa |
| `--pools 6 12 24` | 6 12 24 | valores de `candidate_k`; o do YAML (12) é o principal |
| `--ks 1 3 5 10` | 1 3 5 10 | cortes de `top_k` (máximo = `candidate_k` do YAML) |
| `--repeats 3` | 3 | repetições para medir latência |
| `--skip-r2` | — | roda só B0 e R1, sem PyTorch |
| `--database-name rag_g8` | `rag_g8` | banco dedicado que recebe os esquemas temporários |
| `--b0`, `--r1`, `--r2`, `--gold`, `--corpus`, `--out` | arquivos deste diretório e do G7 | trocar entradas e saída |

## 4. Saídas

Em `experiments/g8/results/<identificador-da-rodada>/` (fora do Git):

- `tabelas.md`: T1 recall@k · T2 MRR, hit@1, recall por documento e cobertura · T3 por perfil · T4 nota do 1º resultado com × sem resposta · T5 latência · T6 posição do 1º trecho relevante por pergunta · T7 tamanho da lista de candidatos · T9 métrica original × modificada · T10 perguntas em que as duas métricas divergem · T8 casos de piora.
- `resultado.json`: manifesto (commit, versões das bibliotecas, revisão do modelo no Hugging Face, hash do gabarito, plataforma, tempos de carga e ingestão), resumo, casos de piora e o ranking de cada pergunta em cada variante.

## 5. Limitações

- O gabarito do G7 consta como `pendente_validacao_humana`. O hash registrado no manifesto identifica a versão usada.
- Corpus pequeno e fictício (12 documentos, 135 trechos, 18 perguntas com resposta): uma pergunta muda o hit@1 em 0,056. Mostra tendência, não generaliza.
- Sem LLM: o experimento não mede fidelidade da resposta nem citações. Como as citações são numeradas na ordem final da lista, elas acompanham o reranking (ver `tests/test_reranking.py`).
- Primeira etapa só lexical: sem Ollama, a combinação com o Embedding (G6) e com o Hybrid (G7) ficou fora.
- Latência medida em CPU de notebook, sem GPU; os tempos variam com a carga da máquina.
