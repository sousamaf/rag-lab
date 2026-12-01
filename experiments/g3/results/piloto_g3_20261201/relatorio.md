# Avaliação G3 — Decomposição

Modo: `retrieval`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 1 | 0 | 0.5 | 0.0 | 0.5 | 68.537 | 0.0 | 1.0 |
| baseline | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 951.948 | 0.0 | 1.0 |
| baseline | sem_resposta | 1 | 0 | — | — | — | 47.596 | 0.0 | 1.0 |
| decomposicao | composta | 1 | 0 | 0.5 | 0.0 | 0.5 | 536.303 | 1.0 | 1.0 |
| decomposicao | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 636.412 | 1.0 | 1.0 |
| decomposicao | sem_resposta | 1 | 0 | — | — | — | 549.056 | 1.0 | 1.0 |
| estruturada | composta | 1 | 0 | 0.5 | 0.0 | 0.5 | 516.988 | 1.0 | 1.0 |
| estruturada | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 1452.226 | 1.0 | 1.0 |
| estruturada | sem_resposta | 1 | 0 | — | — | — | 560.476 | 1.0 | 1.0 |
| referencia | composta | 1 | 0 | 0.5 | 0.0 | 0.5 | 2095.704 | 1.0 | 4.0 |
| referencia | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 2702.185 | 1.0 | 4.0 |
| referencia | sem_resposta | 1 | 0 | — | — | — | 2067.029 | 1.0 | 4.0 |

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
