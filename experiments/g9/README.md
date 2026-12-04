# G9 · Sentence Window

Grupo: Amanda Ribeiro, Allany Miguel e João Pedro Oliveira.
Missão ([docs/missoes.md](../../docs/missoes.md)): **melhorar a segmentação e variar o raio de vizinhança**.

## 1. O que o módulo faz e onde ele atua

O pipeline roda nesta ordem (`MODULE_ORDER` em `src/rag_lab/config.py`):

```
multi_query → hyde → decomposicao → tfidf → bm25 → embedding → hybrid → reranking → SENTENCE → compressao → build_context → LLM
```

1. **Ingestão** (`ingestion.py`): cada documento é cortado em **sentenças**; cada sentença é
   um trecho no banco, com `position` (0, 1, 2…) dentro do documento.
2. **Recuperação** (embedding, BM25…): busca as sentenças mais parecidas com a pergunta.
   Sentença curta é boa para a busca, porque o vetor fica focado.
3. **Sentence Window** (`modules/sentence.py`): para cada sentença recuperada, busca as
   vizinhas do **mesmo documento** (`position - raio` até `position + raio`) e guarda o
   texto ampliado em `context_text`. O campo `text` continua sendo só a sentença original.
4. **build_context** (`pipeline.py`): pega as `top_k` (5) primeiras evidências e envia ao LLM
   o `context_text` delas, até `max_context_chars`.

Ideia central: **busca com sentença pequena, resposta com janela maior**. Exemplo do corpus:
na pergunta L03, a busca acha *"A carteirinha … só libera empréstimos depois de 24 horas."*,
mas a resposta está na frase seguinte, *"Esse intervalo existe para que a equipe confira os
dados…"*. Com raio 1, a frase seguinte também vai para o LLM.

## 2. O que cada pessoa fez (commits na branch `g9-sentence-window`)

| Pessoa | Commit | O que mudou |
| --- | --- | --- |
| Allany | `328d871` | Testes que documentam o comportamento original da janela (raio 0, raio grande, limite de documento) e um teste `xfail` que **prova o problema**: janelas vizinhas repetem sentenças no contexto. |
| Allany | `27195da` | Métricas da janela no envelope: `attributes.sentence_window` com raio, nº de evidências, caracteres antes/depois da janela e pares de janelas sobrepostas. |
| João Pedro | `a373fb9` | **Mesclagem de janelas sobrepostas** (`sentence.merge_overlaps`), erro visível quando a janela vem vazia, corpus fictício (5 documentos), gabarito com 9 perguntas, YAMLs `g9-referencia` e `g9-mesclagem`, `rodar.sh` e `avaliar.py` com a métrica original e a modificada. |
| Amanda | (este commit) | **Segmentador `sentence-v2`**, **janela limitada ao parágrafo**, correção da mesclagem (fecho transitivo), **YAMLs da variação de raio e da segmentação**, `rodar.sh` que ingere o corpus sozinho e `avaliar.py` com três tabelas. Detalhes abaixo. |

### Detalhes da parte da Amanda

**a) Segmentador `sentence-v2`** (`src/rag_lab/ingestion.py`, opção `sentence.splitter`).
O `sentence-v1` original corta em `.`, `!`, `?` e em toda quebra de linha. Problemas:

| Problema no v1 | Exemplo | v2 |
| --- | --- | --- |
| Título markdown vira "sentença" e entra na busca e na janela | `# Empréstimos na Rede Ipê` é o trecho 0 | O título vira o metadado `section` e não é mais trecho |
| Abreviação corta a frase | `O Dr.` / `Silva chegou.` | Lista de abreviações (Dr., Sra., Prof., Av., art., nº, pág., etc.) e iniciais (`J. Souza`) |
| Linha quebrada no meio da frase vira duas sentenças | `Uma frase quebrada` / `em duas linhas.` | Linhas do mesmo parágrafo são unidas |
| Não sabe onde termina o parágrafo | — | Cada trecho grava `paragraph` (0, 1, 2…) nos metadados |

Itens de lista (`- item`, `1. item`) continuam sendo unidades separadas. O padrão continua
`sentence-v1`, então **nada muda para os outros grupos**. Trocar o segmentador exige
**reingerir** os documentos.

**b) Janela limitada ao parágrafo** (opção `sentence.respect_paragraphs`, exige `sentence-v2`).
Com raio 1, a sentença que fecha um parágrafo puxava a primeira frase do parágrafo seguinte,
que muitas vezes é sobre outro assunto. Com a opção ligada, `store.window(..., paragraph=)`
só devolve vizinhas do mesmo parágrafo. A mesclagem também deixa de juntar parágrafos
diferentes. Se a base foi ingerida com v1 (sem `paragraph`), o módulo **falha com mensagem
clara** em vez de ignorar a opção, como pede o contrato.

**c) Correção na mesclagem.** O João já tinha feito a mesclagem. Ela unia uma janela nova à
primeira janela anterior que ela cruzava, mas quando essa janela crescia, podia passar a
cruzar **outra janela criada antes**, e as duas não eram unidas. Resultado: sentenças
repetidas mesmo com `merge_overlaps: true`. Num teste com raio 3, a janela de `02:2`
cresceu para o intervalo [0–8] e passou a cruzar a de `02:9` ([6–12]). Agora a mescla
se repete até não sobrar nenhuma sobreposição. Teste: `test_sentence_window_merge_is_transitive`.

As janelas são lidas em uma única consulta por intervalo. Ao montar o contexto, o
pipeline reserva primeiro as sentenças recuperadas em ordem do ranking, com seus
cabeçalhos de citação. O espaço restante recebe sentenças vizinhas inteiras, por
proximidade, mantendo a ordem do documento. Uma sentença que sozinha excede o
orçamento disponível é cortada a partir do início.

**d) Experimento.** Os YAMLs variam o raio e a segmentação. Cada chamada de
`rodar.sh` cria um projeto Compose com volume PostgreSQL próprio e salva os
resultados em um novo diretório. A mudança de segmentação reingere o corpus no
banco daquela execução.

**e) Testes novos**: 16 testes, em `tests/test_ingestion.py`, `tests/test_modules.py` e
`tests/test_config.py`. Um deles garante que todos os YAMLs `g9-*` usam os mesmos modelos e
módulos, ou seja, que só muda o que está sendo estudado.

## 3. Configurações (cada uma muda UMA coisa)

| YAML | Raio | Mescla | Reposição | Segmentador | Parágrafo | Compare com |
| --- | --- | --- | --- | --- | --- | --- |
| `g9-desligado` (**ablação**: módulo em bypass) | — | — | — | v1 | — | referência |
| `g9-referencia` (**baseline**) | 1 | não | — | v1 | não | — |
| `g9-mesclagem` (**implementação**) | 1 | sim | não | v1 | não | referência |
| `g9-mesclagem-reposicao` | 1 | sim | **sim** | v1 | não | mesclagem |
| `g9-raio0` | 0 | sim | não | v1 | não | mesclagem |
| `g9-raio2` | 2 | sim | não | v1 | não | mesclagem |
| `g9-raio3` | 3 | sim | não | v1 | não | mesclagem |
| `g9-segmentacao` | 1 | sim | não | **v2** | não | mesclagem |
| `g9-paragrafo` | 1 | sim | não | v2 | **sim** | segmentação |

**Mescla** (`sentence.merge_overlaps`) olha só os `top_k` primeiros candidatos, os mesmos que
a referência enviaria ao LLM; recortes do mesmo documento que se cruzam viram um só.
**Reposição** (`sentence.refill`, exige a mescla): sem ela, as vagas liberadas pela mescla
ficam vazias e o LLM recebe exatamente as frases da referência, sem repetição. Com ela, as
vagas são preenchidas pelos próximos candidatos do ranking; quem se cruza com um recorte já
presente é pulado (`attributes.sentence_window.skipped`). Assim a comparação separa os dois
efeitos: tirar a repetição (`g9-mesclagem`) e mandar mais texto (`g9-mesclagem-reposicao`).

Todos usam só o Embedding como recuperador (`embeddinggemma:300m`), `llama3.2:3b`,
`top_k: 5`, `temperature: 0` e `tagging_method: terms`.

## 4. Como rodar o experimento (precisa de Ollama + Docker)

```sh
ollama pull llama3.2:3b
ollama pull embeddinggemma:300m
bash experiments/g9/rodar.sh 1 principal   # desligado, baseline, mesclagem e com reposição
bash experiments/g9/rodar.sh 3             # matriz completa, 3 rodadas por pergunta
uv run python experiments/g9/avaliar.py data/results/g9/run-XXXXXXXX
```

Use o caminho que o coletor imprime ao concluir a execução escolhida. Cada pasta
contém uma cópia do corpus, o gabarito, os YAMLs, os envelopes JSON e
`condicoes.txt`. A avaliação grava `metricas.csv` e `tabelas.md` na mesma pasta.
O coletor encerra seu projeto Compose e remove o volume PostgreSQL ao sair.

## 5. Métricas (pedido do enunciado)

* **Original: recall@k por trecho** (`recall_original`, a definição da turma). Fração dos
  trechos relevantes do gabarito que estão no campo `text` das **evidências finais**, as
  enviadas ao LLM. **O que deixa de captar:** ela olha só a sentença recuperada, não a janela
  que o LLM realmente leu, e dá o mesmo peso a uma frase essencial e a uma frase de contexto.
  E ela **pune a mesclagem**: a evidência absorvida sai da lista mesmo com a frase no
  contexto. Na L01, cai de 3/3 para 1/3 com as três frases no contexto. Esse ponto cego é o
  motivo da métrica modificada.
* **Apoio: recall@k da busca** (`recall_busca`). A mesma fração, nos `top_k` primeiros
  candidatos da **busca** (`retrieval` do único recuperador ativo), antes da janela. Ela é
  igual em todas as configurações com a mesma segmentação: o `avaliar.py` avisa
  ("ATENÇÃO") se não for, e para com erro se houver mais de um recuperador ou o Reranking
  estiver ligado. Serve para separar o que a busca achou do que a janela fez.
* **Modificada: cobertura ponderada do contexto.** Procura cada trecho do gabarito no
  `context_text`, que é o que o LLM recebeu, e dá peso 2 a trecho essencial e peso 1 a
  complementar: `soma dos pesos encontrados / soma de todos os pesos`.
* Medidas de apoio: tamanho do contexto em caracteres, sentenças repetidas no contexto,
  tempo do módulo e tempo do LLM (entradas `sentence` e `generation` do `trace`; sem
  evidência o LLM não é chamado e o tempo fica vazio), citações `[n]` distintas na resposta
  e quantas apontam para uma fonte inexistente (`[0]` ou `n` maior que o número de
  evidências). O script não julga se a citação está correta: isso é leitura humana.
* Perguntas sem resposta (N01, N02) ficam fora das médias. Para elas, olhem a resposta do LLM:
  ele disse que não sabe, ou inventou?

## 6. Pendências antes da entrega

1. **Revisar o gabarito** (`perguntas_gabarito.yaml`): ele foi escrito com auxílio de IA
   antes de qualquer execução. Leiam cada pergunta e trecho e troquem `status_revisao` para
   `revisado`. O enunciado proíbe usar a saída do sistema como gabarito.
2. **Rodar o experimento** numa máquina com Ollama (seção 4) e guardar `condicoes.txt` e
   `tabelas.md`.
3. **Abrir a PR** para o repositório do professor.
4. **Artigo** de até 2 páginas, a partir do rascunho em `artigo_rascunho.md`, com a tabela real.
5. **Seminário** de 5 minutos.
