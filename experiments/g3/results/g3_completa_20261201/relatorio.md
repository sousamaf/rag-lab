# Avaliação G3 — Decomposição

Modo: `retrieval`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 57.57 | 0.0 | 1.0 |
| baseline | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 51.235 | 0.0 | 1.0 |
| baseline | sem_resposta | 4 | 0 | — | — | — | 68.187 | 0.0 | 1.0 |
| baseline | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 63.431 | 0.0 | 1.0 |
| decomposicao | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 970.357 | 1.0 | 2.3125 |
| decomposicao | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 629.601 | 1.0 | 1.0 |
| decomposicao | sem_resposta | 4 | 0 | — | — | — | 622.638 | 1.0 | 1.0 |
| decomposicao | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 591.175 | 1.0 | 1.0 |
| estruturada | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 921.086 | 1.0 | 2.3125 |
| estruturada | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 624.073 | 1.0 | 1.0 |
| estruturada | sem_resposta | 4 | 0 | — | — | — | 639.091 | 1.0 | 1.0 |
| estruturada | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 630.093 | 1.0 | 1.0 |
| referencia | composta | 16 | 0 | 0.8438 | 0.75 | 0.8646 | 2387.564 | 1.0 | 4.0 |
| referencia | literal | 5 | 0 | 1.0 | 1.0 | 1.0 | 2308.257 | 1.0 | 4.0 |
| referencia | sem_resposta | 4 | 0 | — | — | — | 2856.347 | 1.0 | 4.0 |
| referencia | semantica | 5 | 0 | 1.0 | 1.0 | 1.0 | 3142.649 | 1.0 | 4.0 |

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
