# Análise do G8 — Reranking com cross-encoder

## Problema e método

A busca lexical (BM25, TF-IDF) ordena os trechos pelas palavras que eles têm em comum com a pergunta. Quando a pergunta usa outras palavras para dizer a mesma coisa, o trecho certo pode ficar abaixo do `top_k` e não chegar ao LLM. O módulo G8 acrescenta uma segunda passagem: um **cross-encoder** lê a pergunta e cada trecho juntos e dá uma nota de relevância ao par. O experimento compara três variantes que diferem só nessa etapa: **B0**, só a busca; **R1**, o reranking lexical original; e **R2**, o cross-encoder.

Usamos o corpus "Núcleo Aurora" e o gabarito do G7: 12 documentos, 135 trechos e 24 perguntas (6 literais, 6 semânticas, 6 compostas e 6 sem resposta), SHA-256 `046841378bc39d6dd95fd2edefe37f3d91161afed85802925d6e932c68762e32`. Cada pergunta passou pelo orquestrador real, com o LLM trocado por um stub; o trace confirmou `bypass` no B0 e `executed` em R1 e R2 em todas as consultas. A primeira etapa foi BM25 e, separadamente, TF-IDF, com `candidate_k` 6, 12 e 24. O principal é 12, o padrão do laboratório. A latência é a mediana de 3 repetições por pergunta.

Rodada oficial `20261203T170519Z-28baf81e`, de 3 de dezembro de 2026, a partir do commit `5580d7802d49062642c47180bfb12d8b9a347466`:

- modelo `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, revisão `1427fd652930e4ba29e8149678df786c240d8825`;
- sentence-transformers 5.7.0, PyTorch 2.15.0 e transformers 5.24.1;
- Intel Core i5-1334U (13ª geração), em CPU e sem GPU, Linux e Python 3.12.

O manifesto e os rankings completos ficam em `experiments/g8/results/`, só na máquina de quem coletou. As métricas de recuperação são determinísticas: repetir a rodada só muda os tempos.

## Resultado principal (`candidate_k = 12`)

| Busca | Variante | recall@1 | recall@3 | recall@5 | MRR | hit@1 | recall@5 por documento |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | B0 sem reranking | 0,380 | 0,685 | 0,750 | 0,764 | 0,722 | 0,889 |
| BM25 | R1 lexical | 0,361 | 0,546 | 0,593 | 0,701 | 0,667 | 0,806 |
| BM25 | **R2 cross-encoder** | **0,435** | **0,713** | **0,769** | **0,789** | **0,778** | 0,889 |
| TF-IDF | B0 sem reranking | 0,380 | 0,685 | 0,722 | 0,757 | 0,722 | **0,972** |
| TF-IDF | R1 lexical | 0,361 | 0,546 | 0,648 | 0,703 | 0,667 | 0,861 |
| TF-IDF | **R2 cross-encoder** | **0,435** | **0,713** | **0,769** | **0,792** | **0,778** | 0,889 |

Nas duas buscas, o **cross-encoder foi a melhor variante em todas as métricas por trecho**: recall@1 +0,056, recall@5 +0,019 (BM25) e +0,046 (TF-IDF), MRR +0,025 e +0,035. O **reranking lexical foi pior do que não reordenar** em todas elas; com BM25, o recall@5 caiu de 0,750 para 0,593. Isso confirma o piloto da PR #12. O lexical mede quase a mesma coisa que a busca, só que de forma mais grosseira: muitos trechos empatam na mesma fração de palavras, e o desempate por `id` desfaz a ordem que a busca tinha.

Os ganhos do R2 são pequenos em valor absoluto porque se concentram em poucas perguntas. Com 18 perguntas com resposta, uma pergunta vale 0,056 no hit@1. A mudança no hit@1 é **uma pergunta** (S06).

## Por perfil

| Busca | Perfil | B0 recall@5 | R1 recall@5 | R2 recall@5 | B0 MRR | R1 MRR | R2 MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| BM25 | literal | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| BM25 | semântica | 0,306 | 0,056 | 0,306 | 0,292 | 0,103 | 0,367 |
| BM25 | composta | 0,944 | 0,722 | 1,000 | 1,000 | 1,000 | 1,000 |
| TF-IDF | literal | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| TF-IDF | semântica | 0,222 | 0,222 | 0,306 | 0,271 | 0,110 | 0,375 |
| TF-IDF | composta | 0,944 | 0,722 | 1,000 | 1,000 | 1,000 | 1,000 |

- **Literais:** a busca já acerta em 1º; nenhum reranking muda isso, e o cross-encoder **não atrapalhou**.
- **Compostas:** o R2 completou a C03, que tinha 2 de 3 trechos no top 5 e passou a ter os 3. O R1 tirou trechos do top 5.
- **Semânticas:** é onde o cross-encoder tem papel e onde o lexical mais prejudica. O MRR das semânticas subiu de 0,29 para 0,37 no BM25 e de 0,27 para 0,38 no TF-IDF.

## Casos concretos

**S06**: "Por qual motivo as equipes de teste são impedidas de adotar os próprios textos produzidos pelo assistente automatizado como padrão de resposta correta?"

- **Trecho relevante:** está em `08_auditoria_conformidade.md`.
- **B0:** o BM25 pôs em 1º um trecho de `11_deploy_configuracao.md`, que tem palavras em comum com a pergunta mas não a responde, e o relevante em 2º.
- **R1:** o lexical levou o relevante para o 7º lugar, fora do `top_k = 5`; o LLM não o veria.
- **R2:** o cross-encoder o pôs em **1º**, nas duas buscas.

**S05**: troca de nome ou exclusão de um arquivo, em `12_governanca_ingestao_dados.md`.

- **TF-IDF:** o relevante subiu de 8º, fora do `top_k`, para 4º, dentro dele.
- **BM25:** ele desceu de 4º para 5º. Ainda está no `top_k`, mas é o único caso de piora do cross-encoder (tabela abaixo).

| Busca | Variante | Pergunta | Posição no B0 | Depois |
|---|---|---|---:|---:|
| BM25 | R1 | S01 | 1 | 3 |
| BM25 | R1 | S05 | 4 | 7 |
| BM25 | R1 | S06 | 2 | 7 |
| BM25 | **R2** | **S05** | **4** | **5** |
| TF-IDF | R1 | S01 | 1 | 3 |
| TF-IDF | R1 | S06 | 2 | 5 |

O R1 piorou a posição 5 vezes e o R2, 1 vez, de uma posição.

## O teto: o reranking só reordena

S02, S03 e S04 não têm **nenhum** trecho relevante entre os 12 candidatos, em nenhuma das buscas: a cobertura com `candidate_k = 12` é 0,769, igual nas três variantes. Para essas perguntas, nenhum reranking ajuda, porque o trecho nunca chegou à lista. Esse é o maior limite encontrado, e ele está na primeira etapa, não no reranking.

| Busca | candidate_k | Cobertura | B0 recall@5 | R2 recall@5 | R2 MRR | R2, mediana do módulo |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 6 | 0,750 | 0,750 | 0,750 | 0,792 | 482 ms |
| BM25 | 12 | 0,769 | 0,750 | 0,769 | 0,789 | 685 ms |
| BM25 | 24 | 0,861 | 0,750 | **0,806** | **0,811** | 857 ms |
| TF-IDF | 6 | 0,741 | 0,722 | 0,741 | 0,778 | 665 ms |
| TF-IDF | 12 | 0,769 | 0,722 | 0,769 | 0,792 | 526 ms |
| TF-IDF | 24 | 0,843 | 0,722 | **0,787** | **0,810** | 755 ms |

Aumentar a lista **não muda nada no B0**, porque a ordem é a mesma e o top 5 também. Para o R2, a lista maior dá ao modelo mais trechos para promover: com 24 candidatos, ele chegou ao melhor recall@5 e MRR do experimento. O custo cresce com o número de pares avaliados.

## Métrica por documento × por trecho

No TF-IDF, o recall@5 **por documento** caiu de 0,972 (B0) para 0,889 (R2), enquanto o recall@5 **por trecho** subiu. A queda vem de S02 e S04: no B0, o documento certo aparecia no top 5, mas com um trecho que **não** responde à pergunta. O cross-encoder trocou esses trechos por outros que avaliou como mais relevantes, de outros documentos. Como o LLM recebe trechos e não documentos, acertar só o documento não basta, e por isso a métrica principal é por trecho. A queda por documento é registrada aqui como custo observado.

## Perguntas sem resposta

| Busca | Variante | Nota média do 1º, com resposta | Nota média do 1º, sem resposta |
|---|---|---:|---:|
| BM25 | R2 | 1,24 | −4,88 |
| TF-IDF | R2 | 1,18 | −4,88 |

Na média, a nota do cross-encoder separa bem as perguntas sem resposta na base. Por pergunta, porém, as faixas se sobrepõem:

- N02, sobre os parâmetros do índice HNSW, que o corpus não traz, teve nota −0,46;
- várias perguntas semânticas **com** resposta ficaram abaixo disso, como S03 (−5,43) e S06 (−5,01).

Um limiar fixo para o sistema "admitir que não sabe" erraria nessas perguntas. A nota é um sinal útil para estudar, não uma regra pronta.

## Custo

- **Lexical:** o reranking lexical leva menos de 1 ms.
- **Cross-encoder:** a mediana ficou entre **0,5 e 0,7 s por pergunta** com 12 candidatos, nesta CPU de notebook e sem GPU.
- **Carga do modelo:** cerca de 9,5 a 13,7 s, uma vez por processo; a API reaproveita o modelo entre as perguntas.
- **Diferença em relação ao piloto:** o piloto da PR #12 mediu de 14 a 170 ms com os trechos curtos de `examples/documents`; aqui os trechos chegam a 1.000 caracteres, e o custo cresce com o tamanho do par.
- **Ruído:** os tempos variam com a carga da máquina; o TF-IDF com 6 candidatos, por exemplo, saiu mais lento que com 12. Servem como ordem de grandeza, não como medida fina.

Para comparação, a geração no G3, com um LLM de 3B em GPU, levou segundos por resposta. O reranking acrescenta um custo menor do que a geração, mas não desprezível.

## Métrica original × métrica modificada

**Pergunta:** o cross-encoder (R2) coloca os trechos relevantes em posições melhores do que a busca sozinha (B0)?

**Métrica original: recall@5 por trecho.** Ela mede quantos trechos do gabarito chegam ao top 5, que é o que o LLM recebe. O que ela **não capta** aqui é a ordem dentro do top 5. O reranking só reordena: levar o trecho certo do 4º para o 1º lugar não muda o recall@5, mas muda o que o LLM lê primeiro, o que o orçamento de contexto corta por último e para onde aponta a citação `[1]`. O MRR também não resolve, porque olha só o 1º trecho relevante, e as perguntas compostas têm 2 ou 3.

**Métrica modificada: recall@5 ponderado por posição (`recall_pos@5`).** Cada trecho relevante na posição p ≤ 5 vale `1/log2(p + 1)` em vez de 1 (1,00; 0,63; 0,50; 0,43; 0,39), e a soma é dividida pelo melhor valor possível (os n relevantes nas n primeiras posições). Com peso uniforme, ela volta a ser o recall@5. A fórmula e a justificativa estão no [`README.md`](README.md#métrica-original--métrica-modificada).

Não ponderamos por trechos essenciais, como fizeram o G5 e o G2: 33 dos 35 trechos relevantes do gabarito do G7 são essenciais, então esse peso quase não mudaria o resultado. Nesta base, o aspecto que varia entre as configurações é a posição.

Rodada `20261203T234521Z-63fe9f60`, commit `45d9aea`, `candidate_k = 12`. As métricas de recuperação são as mesmas da rodada oficial do #23 (mesmo gabarito, SHA-256 `0468413…`, e mesma revisão do modelo, `1427fd6`).

| Busca | Variante | recall@5 | Δ vs B0 | recall_pos@5 | Δ vs B0 |
|---|---|---:|---:|---:|---:|
| BM25 | B0 sem reranking | 0,750 | — | 0,717 | — |
| BM25 | **R2 cross-encoder** | 0,769 | +0,019 | 0,741 | +0,024 |
| TF-IDF | B0 sem reranking | 0,722 | — | 0,699 | — |
| TF-IDF | **R2 cross-encoder** | 0,769 | +0,046 | 0,746 | +0,047 |

Para referência, o R1 lexical fica abaixo do B0 nas duas métricas (BM25: −0,157 no recall@5 e −0,126 no ponderado).

**Na média, a leitura não muda:** o R2 continua melhor que o B0, por uma margem pequena, nas duas buscas. **Por pergunta, muda.** No BM25, o recall@5 só registra diferença entre B0 e R2 em uma pergunta (C03, que ganhou o terceiro trecho). A métrica ponderada registra diferença em oito (T10 de `tabelas.md`):

| Pergunta | Posições no B0 | Posições no R2 | Δ recall@5 | Δ recall_pos@5 |
|---|---|---|---:|---:|
| S06 (semântica) | 2 | **1** | 0,000 | **+0,369** |
| C03 (composta) | 4, 9, 1 | 3, 2, 1 | +0,333 | +0,329 |
| C06 (composta) | 2, 1, 5 | 1, 2, 3 | 0,000 | +0,053 |
| L01 (literal) | 1, 2 | 1, **3** | 0,000 | −0,080 |
| C01 (composta) | 2, 1 | 1, **3** | 0,000 | −0,080 |
| C04 (composta) | 2, 1 | 1, **3** | 0,000 | −0,080 |
| L03 (literal) | 3, 1 | 4, 1 | 0,000 | −0,043 |
| S05 (semântica) | —, 4 | —, 5 | 0,000 | −0,027 |

- **O ganho que o recall@5 não vê:** em S06, o trecho relevante passou do 2º para o 1º lugar. Para o recall@5, nada mudou.
- **As perdas que o recall@5 não vê:** em L01, C01 e C04, o cross-encoder pôs em 2º um **distrator** entre os dois trechos relevantes. Em L01, a pergunta é sobre o "tempo máximo de vida do token de sessão", e o trecho promovido trata do "tempo máximo de primeira resposta" a incidentes (`10_slas_disponibilidade.md`). Em C01, é um trecho que cita Ed25519 mas não fala de rotação de chaves. Os dois relevantes continuam no top 5, então o recall@5 não muda; o segundo só caiu uma posição.
- **Leitura:** o ganho médio do cross-encoder vem de poucas promoções grandes (S06, C03), que compensam várias perdas pequenas nas perguntas literais e compostas. Essas perdas aparecem como distratores com vocabulário parecido intercalados entre trechos certos. A afirmação do #23 de que o R2 "não piorou perguntas literais nem compostas" vale para o recall@5 e para a posição do 1º trecho relevante, não para a posição do segundo.

**Limitação da comparação:** o peso logarítmico é uma escolha, não uma medida de quanto o LLM aproveita cada posição; outro desconto mudaria o tamanho das diferenças. A amostra continua pequena (18 perguntas com resposta), e o gabarito está como `pendente_validacao_humana`.

## Decisão

1. **Manter o cross-encoder como estratégia do G8**, ativável no YAML. Foi a melhor variante em todas as métricas por trecho, nas duas buscas, nunca piorou perguntas literais ou compostas e teve uma única piora, de uma posição.
2. **Não usar o reranking lexical**: nesta base, ele é pior do que não ter reranking. Ele continua como padrão do código só para não mudar o comportamento dos outros grupos; ativar o reranking com `lexical` não é recomendado.
3. **Usar `candidate_k` maior com o cross-encoder** (24 em vez de 12) quando a latência permitir: foi a melhor combinação, e o custo cresce de forma previsível.
4. **O ganho é limitado pela primeira etapa.** Três das seis perguntas semânticas não foram recuperadas por nenhuma busca lexical. O próximo passo é medir o cross-encoder sobre o Embedding (G6) e o Hybrid (G7), que trazem paráfrases para a lista de candidatos. Isso exige o Ollama, que não estava disponível nesta rodada.

## Limitações

- **Amostra pequena:** 18 perguntas com resposta em um corpus fictício. Os ganhos dependem de poucas perguntas e não devem ser generalizados.
- **Gabarito:** o do G7 consta como `pendente_validacao_humana`.
- **Respostas não avaliadas:** sem LLM, não medimos fidelidade nem citações corretas. As citações seguem a ordem final da lista, como mostra `tests/test_reranking.py`.
- **Primeira etapa:** só busca lexical (BM25 e TF-IDF).
- **Hardware:** latência medida em um notebook, sem GPU.
