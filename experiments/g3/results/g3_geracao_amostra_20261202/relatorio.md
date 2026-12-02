# Avaliação G3 — Decomposição

Modo: `full`. Recuperador: `embedding`. A qualidade principal considera os trechos do `evidence` no top-k.
Uma parte só está coberta quando **todos** os trechos nela anotados aparecem; isso inclui os dois trechos da primeira parte de C13.
Falhas contam como cobertura zero nas perguntas respondíveis e aparecem em coluna própria. Perguntas sem resposta não entram nas médias de cobertura ou recall.

| Configuração | Perfil | n | Falhas | Cobertura partes | Cobertura completa | Recall trecho | Mediana ms | Chats médios | Textos embedded médios |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 6359.16 | 1.0 | 1.0 |
| baseline | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 5078.439 | 1.0 | 1.0 |
| baseline | sem_resposta | 1 | 0 | — | — | — | 2242.857 | 1.0 | 1.0 |
| baseline | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 4279.716 | 1.0 | 1.0 |
| decomposicao | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 3614.821 | 2.0 | 1.0 |
| decomposicao | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 3778.596 | 2.0 | 1.0 |
| decomposicao | sem_resposta | 1 | 0 | — | — | — | 2754.022 | 2.0 | 1.0 |
| decomposicao | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 3447.92 | 2.0 | 1.0 |
| estruturada | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 7414.553 | 2.0 | 1.0 |
| estruturada | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 4183.649 | 2.0 | 1.0 |
| estruturada | sem_resposta | 1 | 0 | — | — | — | 2564.736 | 2.0 | 1.0 |
| estruturada | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 4106.45 | 2.0 | 1.0 |
| referencia | composta | 3 | 0 | 0.5 | 0.3333 | 0.6111 | 5965.727 | 2.0 | 4.0 |
| referencia | literal | 1 | 0 | 1.0 | 1.0 | 1.0 | 5331.245 | 2.0 | 4.0 |
| referencia | sem_resposta | 1 | 0 | — | — | — | 6309.807 | 2.0 | 4.0 |
| referencia | semantica | 1 | 0 | 1.0 | 1.0 | 1.0 | 5584.791 | 2.0 | 4.0 |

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

Fidelidade revisada em 7/24 respostas no arquivo `revisao_humana.csv`. Confira também as citações e observações por pergunta.
