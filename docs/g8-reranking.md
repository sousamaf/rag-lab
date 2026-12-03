# G8 — Reranking com cross-encoder

Módulo: [`src/rag_lab/modules/reranking.py`](../src/rag_lab/modules/reranking.py) ·
Testes: [`tests/test_reranking.py`](../tests/test_reranking.py)

## O que o módulo faz

A busca (TF-IDF, BM25, embeddings ou Hybrid) entrega uma lista de candidatos em
`payload["evidence"]`. O reranking dá uma nova nota a cada candidato e reordena a lista.
Depois dele, `build_context` envia ao LLM apenas os `top_k` primeiros. Um trecho
relevante que a busca deixou em 7º lugar só chega ao LLM se o reranking o puxar
para cima.

| Estratégia | Como dá a nota | Custo |
| --- | --- | --- |
| `lexical` (padrão) | Fração das palavras da pergunta que aparecem no trecho. É a referência do professor, mantida sem alteração | Desprezível |
| `cross_encoder` | Um modelo lê a pergunta e o trecho juntos e devolve a relevância do par | Uma inferência por candidato |

A diferença para os embeddings: no embedding, pergunta e trecho viram vetores
separadamente (bi-encoder) e são comparados depois. No cross-encoder, as duas frases
passam juntas pelo modelo, que compara palavra com palavra (atenção cruzada). É mais
preciso, mas não dá para pré-calcular nada. Por isso ele só é usado na segunda
passagem, sobre poucos candidatos.

## Como ativar

```sh
uv sync --frozen --extra dev --extra rerank   # instala sentence-transformers + PyTorch
```

Em `config/lab.local.yaml`, criado a partir de `config/lab.yaml`, ajuste estas opções.

```yaml
reranking:
  strategy: cross_encoder
  model: cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
  max_length: 512            # não passe do limite do modelo (512 no padrão)
  batch_size: 16
  # device: cpu              # opcional; sem ele, usa GPU se houver
modules:
  reranking: {enabled: true}
```

Execute o diagnóstico com o YAML local.

```sh
uv run rag-lab --config config/lab.local.yaml doctor
```

Com o cross-encoder ativo, o diagnóstico exibe a verificação `reranking_cross_encoder` e
carrega o modelo para detectar erros em `model` ou `device`. Para verificar apenas a
instalação da biblioteca, acrescente `--offline`.
No primeiro uso, o modelo é baixado do Hugging Face (cerca de 470 MB) e fica no cache
local.

Cuidados na instalação:

- **Todo `uv sync` precisa repetir `--extra rerank`.** Um `uv sync` sem ele, como o do
  README ou o `start.ps1 -Install` no Windows, remove o sentence-transformers e o
  PyTorch. O `uv run` não remove nada. No Windows, depois do `-Install`, rode
  `uv sync --frozen --python 3.12 --extra rerank`.
- **O PyTorch é grande.** No Linux, a versão padrão vem com CUDA e ocupa alguns GB.
- **A imagem Docker não inclui o extra.** Rode os experimentos do G8 no modo nativo.
- **Na API, a primeira consulta carrega o modelo** (dezenas de segundos). As seguintes
  reaproveitam o modelo carregado.

## O que fica registrado no envelope

Cada candidato recebe `scores["reranking"]`. No lexical, a nota vai de 0 a 1. No
cross-encoder padrão, é a saída bruta do modelo (logit), que pode ser negativa: só a
ordem entre os candidatos importa. Não compare notas de estratégias diferentes.
O módulo também grava
`attributes["reranking"]`:

```json
{
  "strategy": "cross_encoder",
  "model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
  "candidates": 12,
  "input_order": ["id que a busca pôs em 1º", "..."],
  "output_order": ["id que o reranking pôs em 1º", "..."],
  "load_ms": 0.0,
  "scoring_ms": 310.5
}
```

Com `input_order` e `output_order`, uma única execução mostra a posição do primeiro
trecho relevante **antes e depois** do reranking, sobre os mesmos candidatos.
`load_ms` separa o carregamento do modelo, que só acontece na primeira pergunta do
processo, do tempo de reordenação (`scoring_ms`). Cada `rag-lab query` é um processo
novo: pela CLI, toda pergunta paga o carregamento, e o `scoring_ms` inclui o aquecimento
da primeira inferência. Para medir latência, use a API (`rag-lab serve` e `POST /query`)
e descarte a primeira pergunta.

## Decisões

- **Dependência opcional (`--extra rerank`).** O PyTorch é grande. Os outros grupos e o
  CI não precisam instalá-lo, e os testes usam um modelo falso.
- **Falha visível.** Com `strategy: cross_encoder`, se a biblioteca ou o modelo
  faltarem, o módulo lança `RerankingError` dizendo o que corrigir, e a CLI mostra essa
  mensagem. A API devolve o 503 genérico, como em qualquer falha. O módulo não volta em
  silêncio para a estratégia lexical (contrato em `docs/missoes.md`).
- **Modelo padrão multilíngue.** `mmarco-mMiniLMv2-L12-H384-v1` foi treinado no mMARCO,
  a versão traduzida do MS MARCO que inclui português. Dá para trocar só no YAML por
  outro `CrossEncoder` que devolva uma nota por par, por exemplo
  `BAAI/bge-reranker-v2-m3`, maior e mais lento. Ajuste `max_length` ao limite do modelo
  escolhido.
- **Desempate.** A estratégia lexical desempata pelo `id`, como no código original.
  Como muitos trechos empatam com nota 0, isso pode desfazer a ordem da busca e
  explica parte da piora observada no piloto. O cross-encoder usa ordenação estável:
  em empate, vale a ordem da busca.
- **Só reordena.** O corte continua em `top_k`, no orquestrador. O reranking ordena
  toda a lista recebida, por isso, com ele ativo, a ordem que o Hybrid produziu quase
  deixa de importar (acoplamento A1 do G7): no `lexical`, só o conjunto de candidatos
  importa; no `cross_encoder`, a ordem da busca só decide os empates.

## Experimento

O experimento com gabarito está em [`experiments/g8/`](../experiments/g8/README.md):
sem reranking × `lexical` × `cross_encoder`, com BM25 e TF-IDF, sobre o corpus e o
gabarito do G7. Resultados e decisão em
[`experiments/g8/analise.md`](../experiments/g8/analise.md). Em resumo, o cross-encoder
foi a melhor variante nas métricas por trecho, o `lexical` foi pior do que não
reordenar, e o maior limite está na primeira etapa: três perguntas semânticas não têm
o trecho certo entre os candidatos, e nenhum reranking pode trazê-lo.
