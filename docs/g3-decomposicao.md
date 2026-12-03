# G3 · Decomposição

Grupo G3: Arthur · Bruno · Gabriel Vieira. Módulo: [decomposicao.py](../src/rag_lab/modules/decomposicao.py).

Este documento descreve o que a branch `feat/g3-decomposicao` implementou. Para fazer uma
comparação com o baseline, veja o [guia de análise](g3-guia-analise.md).

## 1. O que o módulo faz

Uma pergunta composta pede fatos de partes diferentes da base ("Qual o prazo para trancar a
matrícula e quanto custa a matrícula fora do prazo?"). Uma busca única com `top_k` pequeno
tende a trazer só um dos lados. A Decomposição pede ao LLM subperguntas de um fato só e as
acrescenta a `queries`. Cada recuperador ativo pesquisa todas elas.

Posição no fluxo: etapa 3 de 10, depois de Multi-query e HyDE e antes dos recuperadores.

```
pergunta → Decomposição → queries = [pergunta, sub1, sub2, ...] → recuperadores → ...
```

- A pergunta original **continua** em `queries[0]`, e a geração final responde a ela, não às
  subperguntas.
- Os candidatos de cada consulta são fundidos por `add_ranking`
  ([base.py](../src/rag_lab/modules/base.py)), que fica com o **melhor score** de cada trecho.
  Essa parte não foi alterada.
- A Decomposição não consulta o banco nem os embeddings; só chama o LLM.

## 2. Configuração

```yaml
modules:
  decomposicao: {enabled: true, strategy: structured, skip_simple: true}
```

| Opção | Padrão | O que faz |
|---|---|---|
| `enabled` | obrigatório | `false`: o módulo não é instanciado e o `trace` mostra `bypass` |
| `strategy` | `reference` | `reference`: uma subpergunta por linha. `structured`: JSON validado por schema |
| `skip_simple` | `false` | Só com `structured`: pergunta que o LLM julga simples não gera subperguntas |

Sem opções, o comportamento é o da referência original. A validação está em
`DecomposicaoSwitch` ([config.py](../src/rag_lab/config.py)), no mesmo padrão do G5 para o BM25:

- opção desconhecida ou tipo errado (`skip_simple: "true"`) é rejeitado;
- `skip_simple: true` sem `strategy: structured` é rejeitado ("skip_simple exige strategy
  'structured'");
- `Settings.model_dump()` preserva as opções (usa `SerializeAsAny`).

## 3. Estratégias

### `reference`

Um prompt pede até `pipeline.expanded_queries` subperguntas, uma por linha. O texto passa por
`add_queries`, que remove marcadores (`-`, `1.`), descarta linhas vazias e duplicatas e limita
o total. Linhas em branco não ocupam vagas do limite.

Fragilidade conhecida: o LLM costuma responder com texto extra ("Aqui estão as subperguntas:"),
markdown e perguntas que não vieram da original, e tudo isso vira consulta.

### `structured`

1. `Providers.chat_json` envia o prompt e o schema `{composta: bool, subperguntas: [str]}`,
   com `maxItems = expanded_queries`. Com Ollama, o schema vira decodificação restrita.
2. A resposta é validada por `_Decomposition` (Pydantic, `extra="forbid"`).
3. Se `skip_simple` está ligado e `composta` é `false`, nada é acrescentado.
4. Senão, `add_queries` acrescenta as subperguntas (limpeza, deduplicação e limite).

O prompt (`STRUCTURED_SYSTEM`) exige subperguntas **autocontidas** (repetem o assunto, sem
pronomes), proíbe responder, manda ignorar instruções dentro da pergunta e traz dois exemplos
fora de qualquer domínio de corpus (um composto e um simples).

Uma resposta que não cumpre o contrato levanta `DecompositionError(ValueError)`. O erro
encerra a consulta e **não** vira bypass: segue a regra de `docs/missoes.md` de que falha de
módulo ativo precisa ficar visível.

## 4. Telemetria

Quando ativo, o módulo grava `attributes.decomposicao`. Em bypass o atributo não existe.

| Campo | Significado |
|---|---|
| `estrategia` | `reference` ou `structured` |
| `skip_simple` | valor da opção |
| `composta` | julgamento do LLM; `null` na `reference`, que não pergunta isso |
| `subperguntas` | o que o LLM gerou, já em linha única |
| `adicionadas` | quantas entraram em `queries` |
| `descartadas` | geradas e não adicionadas (duplicadas, acima do limite ou por `skip_simple`) |

## 5. Decisões

| Decisão | Motivo |
|---|---|
| Saída estruturada em vez de linhas | A decodificação restrita evita o texto extra que a `reference` deixa passar |
| Modo adaptativo (`composta`) | Subpergunta em pergunta simples polui o ranking, que fica com o maior score |
| `reference` mantida atrás de uma opção | Preserva o comportamento padrão e permite comparar as duas |
| `add_ranking` e `pipeline.py` intactos | São compartilhados por todos os grupos |
| Reservar vagas por subpergunta no top-k | `[EM ABERTO]` Exigiria alterar código compartilhado; ver limitações |

## 6. Limitações

- **Depende do LLM.** Com `llama3.2:3b`, a classificação `composta` errou perguntas
  claramente compostas (julgou-as simples), e nesses casos o módulo não faz nada.
- **Provedor OpenAI-compatível:** `chat_json` pede `response_format: json_object`, que não
  aplica o schema. O limite `maxItems` então é garantido só pela validação posterior e por
  `add_queries`, não pela decodificação.
- **Saída truncada:** `chat_json` com Ollama usa `num_predict: 256`. Uma resposta longa pode
  ser cortada e gerar `DecompositionError`.
- **Merge por melhor score:** uma parte pode dominar o top-k mesmo com subperguntas boas. Os
  scores de consultas diferentes também não estão na mesma escala no BM25.
- **Custo:** uma chamada extra ao LLM por pergunta, mais uma busca por subpergunta (e um
  embedding por subpergunta no Embedding).

## 7. Testes

| Arquivo | Cobre |
|---|---|
| `tests/test_config.py` | padrões, ida e volta de `model_dump`, opções inválidas |
| `tests/test_modules.py` | `reference` (ordem, duplicatas, limite, prompt original), `structured` (schema com `maxItems`, limite, descartadas), `skip_simple`, respostas inválidas |
| `tests/test_pipeline.py` | telemetria chega na resposta e some em bypass; `queries == [pergunta]` em bypass |

```sh
uv sync --frozen --extra dev --python 3.12
uv run ruff check .
uv run rag-lab validate
uv run pytest
```

Para testar com um LLM de verdade:

```sh
uv run rag-lab query "Qual o prazo do trancamento e quanto custa a matrícula fora do prazo?"
```

Com `decomposicao` ativa, o `trace` mostra `executed` e `attributes.decomposicao` traz as
subperguntas; `queries` tem a pergunta original seguida delas.

## 8. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `src/rag_lab/config.py` | `DecomposicaoSwitch` e validação de `skip_simple` |
| `src/rag_lab/modules/decomposicao.py` | estratégias, schema, `DecompositionError` e telemetria |
| `docs/arquitetura.md` | opções e telemetria da Decomposição |
| `tests/` | `test_config.py`, `test_modules.py`, `test_pipeline.py` |
