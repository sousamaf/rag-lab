# Avaliação G3 — Decomposição

Modo: `full`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 5002.268 | 1.0 | 1.0 |
| baseline | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 3481.056 | 1.0 | 1.0 |
| baseline | sem_resposta | 1 | 0 | — | — | — | 1985.308 | 1.0 | 1.0 |
| baseline | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 3934.425 | 1.0 | 1.0 |
| decomposicao | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 5313.496 | 2.0 | 1.0 |
| decomposicao | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 1596.345 | 2.0 | 1.0 |
| decomposicao | sem_resposta | 1 | 0 | — | — | — | 1438.339 | 2.0 | 1.0 |
| decomposicao | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 3353.97 | 2.0 | 1.0 |
| estruturada | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 4626.584 | 2.0 | 1.0 |
| estruturada | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 2901.283 | 2.0 | 1.0 |
| estruturada | sem_resposta | 1 | 0 | — | — | — | 2160.005 | 2.0 | 1.0 |
| estruturada | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 3596.221 | 2.0 | 1.0 |
| referencia | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 6964.496 | 2.0 | 4.0 |
| referencia | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 4444.242 | 2.0 | 4.0 |
| referencia | sem_resposta | 1 | 0 | — | — | — | 5193.319 | 2.0 | 4.0 |
| referencia | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 7091.272 | 2.0 | 4.0 |

## Diferenças nas perguntas compostas

### referencia

Melhorou: nenhuma. Piorou: nenhuma.

### estruturada

Melhorou: nenhuma. Piorou: nenhuma.

### decomposicao

Melhorou: nenhuma. Piorou: nenhuma.

## Falhas

Total: 0.


## Revisão humana pendente

Confira fidelidade das respostas às fontes e correção das citações em uma bateria `--mode full`. O modo `retrieval` omite a geração final.
