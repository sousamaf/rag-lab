# Avaliação G3 — Decomposição

Modo: `retrieval`. Recuperador: `embedding`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 45.975 | 0.0 | 1.0 |
| baseline | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 57.298 | 0.0 | 1.0 |
| baseline | sem_resposta | 4 | 0 | — | — | — | 41.572 | 0.0 | 1.0 |
| baseline | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 51.121 | 0.0 | 1.0 |
| decomposicao | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 972.659 | 1.0 | 2.3125 |
| decomposicao | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 573.679 | 1.0 | 1.0 |
| decomposicao | sem_resposta | 4 | 0 | — | — | — | 530.202 | 1.0 | 1.0 |
| decomposicao | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 542.658 | 1.0 | 1.0 |
| estruturada | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 1003.615 | 1.0 | 2.3125 |
| estruturada | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 568.082 | 1.0 | 1.0 |
| estruturada | sem_resposta | 4 | 0 | — | — | — | 532.165 | 1.0 | 1.0 |
| estruturada | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 543.355 | 1.0 | 1.0 |
| referencia | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 2285.56 | 1.0 | 4.0 |
| referencia | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 2423.239 | 1.0 | 4.0 |
| referencia | sem_resposta | 4 | 0 | — | — | — | 2876.589 | 1.0 | 4.0 |
| referencia | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 3410.191 | 1.0 | 4.0 |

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
