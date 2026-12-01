# Avaliação G3 — Decomposição

Modo: `retrieval`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 55.598 | 0.0 | 1.0 |
| baseline | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 67.779 | 0.0 | 1.0 |
| baseline | sem_resposta | 4 | 0 | — | — | — | 57.511 | 0.0 | 1.0 |
| baseline | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 76.68 | 0.0 | 1.0 |
| decomposicao | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 870.506 | 1.0 | 2.3125 |
| decomposicao | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 561.897 | 1.0 | 1.0 |
| decomposicao | sem_resposta | 4 | 0 | — | — | — | 560.269 | 1.0 | 1.0 |
| decomposicao | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 555.618 | 1.0 | 1.0 |
| estruturada | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 942.69 | 1.0 | 2.3125 |
| estruturada | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 592.178 | 1.0 | 1.0 |
| estruturada | sem_resposta | 4 | 0 | — | — | — | 535.532 | 1.0 | 1.0 |
| estruturada | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 587.925 | 1.0 | 1.0 |
| referencia | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 2138.801 | 1.0 | 4.0 |
| referencia | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 2665.076 | 1.0 | 4.0 |
| referencia | sem_resposta | 4 | 0 | — | — | — | 2717.341 | 1.0 | 4.0 |
| referencia | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 3106.368 | 1.0 | 4.0 |

## Diferenças nas perguntas compostas

### referencia

Melhorou: nenhuma. Piorou: nenhuma.

### estruturada

Melhorou: nenhuma. Piorou: nenhuma.

### decomposicao

Melhorou: nenhuma. Piorou: nenhuma.

## Falhas

Total: 0.


## Revisão humana

Esta bateria mede só recuperação; a geração final foi omitida.
