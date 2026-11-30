# G3 · Guia para analisar e comparar a Decomposição

Este guia é para quem vai montar **a própria** análise da Decomposição no `rag-lab`: corpus,
gabarito, métricas e comparação com o baseline. O que o módulo faz está em
[g3-decomposicao.md](g3-decomposicao.md). Aqui estão o que decidir, como medir, como montar
o ambiente e as armadilhas que já custaram tempo.

## 1. O que você vai responder

> A Decomposição melhora a recuperação de perguntas compostas em relação ao baseline
> (módulo em bypass)? A que custo? Onde ela piora?

Entregáveis da disciplina (segundo o professor): o código, o experimento (métrica, baseline,
resultado e tabela comparativa) e um texto curto com o que é RAG, o que o módulo faz, como faz
e qual a problemática. Um resultado negativo bem documentado vale: `docs/missoes.md` pede
para registrar os casos em que a técnica piorou e para não concluir com uma única resposta que
pareceu boa.

## 2. O que já existe

| Peça | Onde |
|---|---|
| Módulo, estratégias e telemetria | [decomposicao.py](../src/rag_lab/modules/decomposicao.py) |
| Opções do YAML | `DecomposicaoSwitch` em [config.py](../src/rag_lab/config.py) |
| Contrato do envelope e protocolo geral | [arquitetura.md](arquitetura.md), [missoes.md](missoes.md) |

Não existe corpus, gabarito, script de avaliação nem cálculo de métricas no repositório: isso
é o seu trabalho. Os outros grupos organizaram os deles em `experimentos/` (G5) e
`experiments/` (G7); escolha uma das duas e use o prefixo do grupo (`g3`).

## 3. O que decidir antes de rodar

### 3.1 Corpus

O ponto mais importante. A Decomposição só ajuda quando **uma busca única falha**. Se o corpus
é pequeno e limpo, o baseline já acerta quase tudo e não sobra o que medir (efeito teto).

- Prefira um **domínio fictício** com valores inventados, para o LLM não responder de
  memória.
- Escreva documentos curtos, **uma sentença por linha**: o ingestor divide por sentença e a
  posição de cada trecho (`arquivo:posição`, a partir de 0) é o que o gabarito referencia.
  Ponto seguido de espaço no meio da frase ("Art. 5") divide a sentença: evite, e confira os
  trechos com `iter_document_chunks`.
- Para as compostas, coloque cada parte em **documentos diferentes**, com vocabulário diferente
  entre si, e inclua **distratores** que dividam palavras com uma das partes.
- Inclua um documento fora do tema.
- Quanto maior e mais confuso o corpus, mais a técnica tem a mostrar.

### 3.2 Gabarito

Formato usado pelos outros grupos, que vale a pena manter para poder comparar:

```json
{"id": "C1", "perfil": "composta", "pergunta": "…",
 "partes": [["a.md:3"], ["b.md:1"]], "relevantes": ["a.md:3", "b.md:1"],
 "deve_conter": ["fato da parte 1", "fato da parte 2"]}
```

- Perfis: literal, semântica (parafraseada), **composta** e sem resposta (*near-miss* e fora do
  domínio). Faça muitas compostas: 12 deram diferenças de 1 ou 2 perguntas, o que é pouco.
- `partes` é um grupo de trechos por fato pedido. Sem isso você só mede recall, que não diz se
  **cada lado** da pergunta foi coberto.
- **Escreva o gabarito antes da primeira execução** e registre o hash dele. Nunca use a saída
  do sistema como gabarito.
- Confira por teste que todo rótulo existe no corpus (`iter_document_chunks`).

### 3.3 Métricas

| Métrica | Para que serve |
|---|---|
| `cobertura_partes` | **Principal.** Fração das partes com ao menos um trecho relevante no top-k |
| `cobertura_completa` | 1 se todas as partes foram cobertas, senão 0 |
| `recall_trecho`, `recall_documento` | Comparável com o G5 e o G7 |
| `mrr` / posição do 1º relevante | O que a técnica faz com perguntas simples |
| sem resposta | Quantos trechos voltam e o score do 1º (o recuperador não se recusa; quem recusa é o LLM) |
| chamadas ao LLM, nº de consultas, latência | Custo |
| citações `[n]` válidas, precisão das fontes, cobertura de `deve_conter` | Geração, só como secundária |

Para a geração, o LLM pequeno cita pouco e mal, e as medidas automáticas são heurísticas:
reserve tempo para conferir as respostas **à mão** (fidelidade às fontes, citações corretas).

### 3.4 Braços de comparação

| Braço | Config |
|---|---|
| baseline | `decomposicao: {enabled: false}` (bypass) |
| referência | `{enabled: true}` |
| estruturada | `{enabled: true, strategy: structured}` |
| adaptativa | `{enabled: true, strategy: structured, skip_simple: true}` |

Mantenha **iguais** corpus, perguntas, modelos, `top_k`, `candidate_k` e `temperature`. Ative
**um** recuperador por bateria (Embedding ou BM25): deixar vários ligados mistura os efeitos.
Se quiser variar `top_k` ou o modelo de chat, faça isso como análise à parte e **diga que foi
decidida depois de ver os resultados**.

### 3.5 Parâmetro de verificação ("está funcionando?")

Antes de comparar, prove que o módulo executa e que o baseline é de fato baseline:

- com o módulo ativo: `trace` com `decomposicao: executed` e `attributes.decomposicao` com
  subperguntas;
- em bypass: `trace` com `bypass`, `attributes` sem `decomposicao` e `queries == [pergunta]`.

## 4. Ambiente

Você precisa de PostgreSQL com **pgvector** e do Ollama com os dois modelos do `lab.yaml`
(`llama3.2:3b` e `embeddinggemma:300m`). Exemplo com Docker, com volumes nomeados:

```yaml
name: ragg3
services:
  postgres:
    image: pgvector/pgvector:pg16
    environment: {POSTGRES_USER: rag, POSTGRES_PASSWORD: rag, POSTGRES_DB: rag_g3}
    ports: ["127.0.0.1:5432:5432"]
    volumes: [ragg3_postgres_data:/var/lib/postgresql/data]
  ollama:
    image: ollama/ollama:0.40.19
    ports: ["127.0.0.1:11434:11434"]
    volumes: [ragg3_ollama:/root/.ollama]
    # com GPU NVIDIA: deploy.resources.reservations.devices (driver nvidia, count all)
volumes:
  ragg3_postgres_data:
  ragg3_ollama:
```

```sh
docker compose up -d --wait
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull embeddinggemma:300m
```

Use um banco só seu (`rag_g3`): outros grupos ingerem corpora diferentes e o
`rag_chunks` não tem coleções separadas.

```sh
export DATABASE_URL=postgresql://rag:rag@127.0.0.1:5432/rag_g3
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export RAG_TAG_CLASSIFIER=terms        # evita uma chamada ao LLM por trecho na ingestão
uv run rag-lab --config <seu.yaml> ingest <pasta-do-corpus>
```

## 5. Rodando o pipeline por script

O padrão dos outros grupos: carregar o YAML, ligar só o recuperador e a Decomposição conforme
o braço, e rodar o `Pipeline` por pergunta.

```python
settings = load_settings("seu.yaml")
providers = Providers(settings)

data = settings.model_dump()
for name in data["modules"]:
    data["modules"][name] = {"enabled": False}
data["modules"]["embedding"] = {"enabled": True}
data["modules"]["decomposicao"] = {"enabled": True, "strategy": "structured", "skip_simple": True}
arm_settings = Settings.model_validate(data)

pipeline = Pipeline(Services(arm_settings, PostgresStore(settings.database_url), providers))
envelope = pipeline.run(Envelope(question="…", attributes={"grupo": "G3"})).model_dump(mode="json")
top = [f"{e['source']}:{e['position']}" for e in envelope["evidence"]]
```

Dicas que economizam retrabalho:

- **Isole a recuperação.** Para medir a busca, troque só a geração final por um texto fixo: um
  wrapper de `Providers` que devolve o texto quando o prompt de sistema começa com
  `"Você é um assistente didático"` e delega o resto. O mesmo wrapper pode **contar chamadas**
  a `chat`, `chat_json` e `embed`.
- A pergunta original continua em `queries[0]`; as subperguntas estão em `queries[1:]`.
- `evidence` já é o top-k final; `retrieval` guarda os candidatos por recuperador.
- Uma `DecompositionError` é uma `ValueError` e derruba a consulta: no script, capture-a e
  registre como **falha** (conte quantas), para não abortar a bateria toda.
- Salve o envelope de cada pergunta e um manifesto: commit (e se havia alterações pendentes),
  data, modelos, hardware, hash do gabarito. Rode a versão oficial a partir de um commit limpo.

## 6. Armadilhas que já aconteceram

| Sintoma | Causa | O que fazer |
|---|---|---|
| Cada consulta demora de 2 a 130 s no Windows | `localhost` tenta IPv6 primeiro, em cada conexão | Use `127.0.0.1` no `DATABASE_URL` e no `OLLAMA_BASE_URL` |
| "A base contém embeddings ausentes ou de outra configuração" | A chave dos embeddings inclui provedor, **URL**, modelo e dimensão. Trocar `localhost` por `127.0.0.1`, o modelo ou a dimensão invalida a base | Reingira o corpus com a mesma configuração da bateria |
| `doctor` falha com `ReadTimeout` na primeira vez | Carga fria do modelo (e do download, se estiver puxando) | Aqueça o modelo com uma chamada e rode de novo |
| `DecompositionError` com JSON cortado | `chat_json` usa `num_predict: 256` no Ollama | Pergunta muito longa gera resposta longa; encurte ou registre como falha |
| Subperguntas com texto extra e markdown | É a estratégia `reference`, que não valida a saída | Comparar com `structured` é justamente o experimento |
| As 3 repetições saem idênticas | Com `temperature: 0` o resultado é determinístico | Repetir só adianta se variar a temperatura, o prompt ou o modelo |
| Posição errada no gabarito | O ingestor divide por sentença **e** por linha | Confira os rótulos com `iter_document_chunks` |
| Resultado que não reproduz | Banco compartilhado com outro corpus | Banco exclusivo (`rag_g3`) e reingestão antes de cada bateria |

## 7. Como evitar conclusões fracas

- **Não ajuste o prompt com as perguntas do gabarito.** Se for ajustar, use perguntas de
  desenvolvimento separadas e congele o prompt antes da bateria. Foi o que o G3 fez.
- Com poucas compostas, uma pergunta muda muito a média. Reporte por pergunta, mostre os casos
  em que a técnica **ajudou e piorou**, e diga que a amostra é pequena.
- O que não estava previsto antes de ver os resultados (por exemplo, variar `top_k`) é
  **exploratório**: marque como tal.
- Registre divergências entre o planejado e o feito, em vez de reescrever o plano.

## 8. O que o G3 observou (hipóteses, não respostas)

Os números abaixo vêm de um corpus pequeno e fácil. Trate-os como pontos de partida.

- Com `top_k=5` o baseline já cobria quase tudo e a Decomposição não ganhou. A diferença
  apareceu só com `top_k` menor e só com o Embedding, de 1 ou 2 perguntas.
- A `reference` piorou perguntas simples (principalmente no BM25) por decompor tudo e deixar
  passar texto extra do LLM.
- O `llama3.2:3b` classificou como simples várias perguntas claramente compostas, e nesses
  casos a técnica não age.
- Mesmo com boas subperguntas, uma parte pode ficar de fora do top-k, porque o ranking final
  fica com o melhor score por trecho.

Hipóteses que valem testar na sua versão: corpus maior e mais confuso; um modelo de chat maior;
mais subperguntas (`expanded_queries`); comparar com Multi-query para ver o que a decomposição
tem de diferente.

## 9. Checklist

- [ ] Corpus fictício, uma sentença por linha, partes das compostas em documentos diferentes
- [ ] Gabarito escrito antes de rodar, com `partes`, `relevantes` e `deve_conter`; hash registrado
- [ ] Teste de que os rótulos do gabarito existem no corpus
- [ ] Baseline em bypass verificado (`trace`, `attributes`, `queries`)
- [ ] Um recuperador por bateria; tudo o mais constante entre os braços
- [ ] Métricas principais definidas e justificadas (por que `cobertura_partes`?)
- [ ] Custo medido (chamadas ao LLM, consultas, latência)
- [ ] Casos concretos em que a técnica ajudou e piorou
- [ ] Manifesto (commit limpo, modelos, hardware, hash do gabarito)
- [ ] Limitações e divergências registradas
- [ ] `ruff`, `rag-lab validate` e `pytest` passando
