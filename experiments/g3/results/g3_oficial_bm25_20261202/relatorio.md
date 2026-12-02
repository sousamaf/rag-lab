# Avaliação G3 — Decomposição

Modo: `retrieval`. Recuperador: `bm25`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 16 | 0 | 0.75 | 0.5625 | 0.7604 | 21.881 | 0.0 | 0.0 |
| baseline | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 28.805 | 0.0 | 0.0 |
| baseline | sem_resposta | 4 | 0 | — | — | — | 19.023 | 0.0 | 0.0 |
| baseline | semantica | 5 | 0 | 0.6 | 0.6 | 0.6 | 27.698 | 0.0 | 0.0 |
| decomposicao | composta | 16 | 0 | 0.75 | 0.5625 | 0.7604 | 920.221 | 1.0 | 0.0 |
| decomposicao | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 561.516 | 1.0 | 0.0 |
| decomposicao | sem_resposta | 4 | 0 | — | — | — | 531.595 | 1.0 | 0.0 |
| decomposicao | semantica | 5 | 0 | 0.6 | 0.6 | 0.6 | 543.645 | 1.0 | 0.0 |
| estruturada | composta | 16 | 0 | 0.75 | 0.5625 | 0.7604 | 945.354 | 1.0 | 0.0 |
| estruturada | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 682.656 | 1.0 | 0.0 |
| estruturada | sem_resposta | 4 | 0 | — | — | — | 524.508 | 1.0 | 0.0 |
| estruturada | semantica | 5 | 0 | 0.6 | 0.6 | 0.6 | 606.87 | 1.0 | 0.0 |
| referencia | composta | 16 | 0 | 0.75 | 0.5625 | 0.7604 | 2758.204 | 1.0 | 0.0 |
| referencia | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 2251.789 | 1.0 | 0.0 |
| referencia | sem_resposta | 4 | 0 | — | — | — | 3260.319 | 1.0 | 0.0 |
| referencia | semantica | 5 | 0 | 0.8 | 0.8 | 0.8 | 2815.827 | 1.0 | 0.0 |

## Diferenças nas perguntas compostas

### referencia

Melhorou: C02. Piorou: C15.

### estruturada

Melhorou: nenhuma. Piorou: nenhuma.

### decomposicao

Melhorou: nenhuma. Piorou: nenhuma.

## Falhas

Total: 0.


## Revisão humana

Esta bateria mede só recuperação; a geração final foi omitida.
