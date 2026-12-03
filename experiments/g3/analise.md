# Análise do G3 — Decomposição

## Problema e método

Em RAG, o sistema recupera trechos de uma base documental e usa esses trechos para responder a uma pergunta. Uma pergunta composta pede mais de um fato; uma busca pela pergunta inteira pode deixar um deles fora do `top_k`. O módulo G3 usa um LLM para gerar subperguntas e inclui a pergunta original nas consultas. O experimento testa se isso aumenta a **cobertura das partes** da pergunta e quanto custa em chamadas e tempo.

O corpus fictício da Universidade Lúmen tem 12 documentos e 127 trechos. O gabarito foi fechado antes da primeira consulta: 30 perguntas (5 literais, 5 semânticas, 16 compostas e 4 sem resposta), SHA-256 `3182862ae414d2922b21ad88c8cfbe141d02ed291b0e6bc80f130160363a2e28`. Nas compostas, cada parte corresponde a um fato anotado. A cobertura de uma parte exige que todos os trechos anotados para ela apareçam no `top_k`; em C13, por exemplo, a regra de cancelamento e a data da primeira aula são necessárias juntas.

Foram comparados quatro braços: `baseline` (módulo desligado), `referencia` (texto livre), `estruturada` (JSON validado) e `decomposicao` (JSON validado com `skip_simple`). O recuperador Embedding foi o mesmo em todos os braços, com `top_k=5`, `candidate_k=12`, limite de três subperguntas, temperatura zero, `embeddinggemma:300m` e `llama3.2:3b`. O corpus foi carregado no banco dedicado `rag_g3_lumen`. A coleta oficial fez uma repetição por pergunta e braço, totalizando **120 consultas sem falhas**.

A bateria de 2 de dezembro de 2026 rodou a partir do commit `44e6532fc973020b9d08dace9cb1f13cf9a9a43b`, publicado em `feat/g3-decomposicao`, com `git.dirty=false` no manifesto, Ollama 0.40.19 em container com GPU e digest `a80c4f17acd5` do `llama3.2:3b`. O manifesto e os envelopes brutos estão em `data/results/g3/g3_oficial_embedding_20261202/`, só na máquina de quem coletou. As tabelas estão em `data/results/g3/g3_oficial_embedding_20261202/`. A bateria de Embedding de 1º de dezembro, feita com o Ollama nativo, teve a mesma cobertura em todas as 120 consultas; só o MRR do braço `referencia`, que depende do texto livre gerado pelo LLM, e os tempos mudaram.

## Resultado principal: recuperação

| Braço | Cobertura média das partes, 16 compostas | Todas as partes, 16 compostas | MRR, 16 compostas | Mediana por consulta, 16 compostas | Chats extras médios | Textos enviados ao embedding, média |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0,8438 | 12/16 | 0,7917 | 45,98 ms | 0 | 1 |
| referencia | 0,8438 | 12/16 | 0,9688 | 2.285,56 ms | 1 | 4 |
| estruturada | 0,8438 | 12/16 | 0,8958 | 1.003,62 ms | 1 | 2,3125 |
| decomposicao | 0,8438 | 12/16 | 0,8958 | 972,66 ms | 1 | 2,3125 |

**Nenhum braço melhorou nem piorou a cobertura das partes em qualquer uma das 16 perguntas compostas.** O MRR aumentou, indicando que trechos relevantes apareceram mais cedo na lista em alguns casos, mas a métrica principal não mudou. O baseline já cobria integralmente 12/16 compostas; nas outras, C01, C03 e C07 cobriam metade das partes, e C13 nenhuma. Há espaço para melhora, mas as consultas adicionais não o converteram em cobertura no `top_k` final.

Na C07, que pedia a carga mínima do estágio e a duração máxima do intercâmbio, o modo `referencia` trouxe o trecho sobre o intercâmbio da 3ª para a 1ª posição. O trecho com a carga mínima do estágio ficou fora dos cinco primeiros resultados nos dois braços. A posição do primeiro trecho relevante melhorou e a cobertura ficou em 1 de 2 partes.

Nas 10 perguntas literais e semânticas, todos os braços tiveram cobertura completa. O modo `structured` classificou somente 8/16 compostas como compostas, deixando C01, C02, C04, C05, C07, C08, C13 e C14 sem subperguntas. Entre as quatro compostas não cobertas pelo baseline, apenas C03 gerou subperguntas no modo adaptativo, sem ganho de cobertura. `estruturada` e `decomposicao` produziram os mesmos resultados de recuperação nesta bateria: para as perguntas julgadas simples, o próprio prompt estruturado retornou lista vazia, mesmo sem `skip_simple`.

A estratégia `referencia` acrescentou três consultas em todas as 30 perguntas, inclusive nas 14 que não eram compostas. Em 29/30 apareceu uma linha introdutória entre as consultas, como “Aqui estão as subperguntas pesquisáveis:”. Isso explica parte do custo e mostra a fragilidade do formato livre. A estratégia estruturada evitou essas linhas, mas ainda chamou o LLM para classificar **todas** as perguntas. Nas quatro sem resposta, todos os braços retornaram cinco trechos; isso, por si só, não significa que a base contenha a resposta. O score do primeiro trecho não deve ser tratado como probabilidade de resposta correta.

## Amostra exploratória: respostas completas

Depois de ver os resultados de recuperação, foram selecionadas C01, C02, C13, L01, S01 e N01 para uma bateria `full` de 24 respostas com Embedding. **A escolha foi posterior à análise e não serve para estimar a qualidade média das 30 perguntas.** A revisão manual abaixo foi feita na amostra de 1º de dezembro (`data/results/g3/g3_geracao_amostra_20261201/revisao_humana.csv`), coletada com o Ollama nativo a partir do commit que não existe mais no histórico.

Rubrica manual de fidelidade: **2** = resposta completa e sustentada; **1** = fatos pedidos corretos, mas com afirmação adicional sem apoio; **0** = valor essencial errado, abstenção indevida ou inferência que contradiz o corpus. Em `citacoes_corretas_s_n`, `s` exige apoio dos trechos citados para as afirmações factuais centrais; a abstenção correta de N01 não exige citação numérica e ficou sem nota nessa coluna. Somar notas nesta amostra pequena não é uma comparação causal dos braços.

| Caso | Observação na revisão |
| --- | --- |
| C01 | Todos recuperaram o fim da matrícula regular (12 de março), mas não o prazo de trancamento (25 de março). As respostas omitiram o segundo fato e algumas sugeriram prazos sem apoio. |
| C02 | Os trechos de 18 de março e 40 créditos estavam no `top_k`. Baseline e estruturada responderam os dois fatos. A referência acrescentou uma implicação sem apoio sobre a residência. O modo adaptativo respondeu **16 de março**, contrariando o próprio trecho recuperado que dizia 18. Como as evidências do baseline e do adaptativo eram iguais, essa diferença de geração isolada não pode ser atribuída à recuperação pela decomposição. |
| C13 | Faltaram a data da primeira aula (24 de março) e o prazo do certificado (cinco dias úteis após a homologação da última nota). Todas as respostas falharam; houve datas inventadas para o cancelamento. |
| L01 | Todos responderam corretamente 12 de março com citação adequada. |
| S01 | Todos recuperaram o trecho que fixa **pelo menos 120 horas**, mas o LLM se absteve indevidamente. Trata-se de falha de geração, não de recuperação. |
| N01 | Todos se abstiveram corretamente: o corpus não informa taxa de inscrição da bolsa Prisma. |

A amostra foi repetida em 2 de dezembro a partir do commit `44e6532`, no Ollama em container (`data/results/g3/g3_geracao_amostra_20261202/`). A recuperação foi a mesma, mas **17 das 24 respostas mudaram de texto**, e só as 7 respostas idênticas mantiveram a nota manual. As 17 restantes foram revisadas em 2 de dezembro de 2026, pela mesma rubrica, em uma primeira passada feita e ainda sem releitura independente do grupo. Nas 24 respostas, 9 receberam nota 2 (L01 e N01 em todas as configurações e a C02 da decomposição), 10 receberam nota 1 e 5 receberam nota 0 (S01 em todas as configurações e a C13 da referência). A mudança mais visível foi na C02: com os mesmos cinco trechos nos três braços, desta vez o adaptativo respondeu 18 de março e 40 créditos, a estruturada concluiu 16 de março e o baseline acrescentou um valor em reais que não está no corpus. Mesmo com temperatura zero, a geração varia com o ambiente de execução do modelo; uma diferença de resposta entre braços com as mesmas evidências não pode ser atribuída à decomposição.

## Interpretação e limites

Com este corpus, `top_k=5` e esses modelos, **não há evidência de ganho de cobertura pelo G3**. Há melhora de posição de trechos relevantes, acompanhada de uma chamada adicional ao LLM e maior latência. A classificação incorreta de perguntas compostas e a fusão por melhor score dos candidatos ajudam a explicar a falta de ganho; a bateria não isola causalmente o peso de cada mecanismo. A geração mostrou falhas mesmo com evidência correta, portanto a cobertura de recuperação não deve ser apresentada como qualidade da resposta final.

A bateria de recuperação foi feita a partir de um commit limpo e publicado e possui manifesto reproduzível. Ainda há **uma única repetição** por braço, e os tempos dependem da carga local. Trocar o Ollama nativo pelo container mudou o texto livre da `referencia` e as respostas finais, mas não a cobertura. A amostra `full` permanece exploratória porque foi escolhida depois de ver os resultados de recuperação. Mudanças de `top_k`, corpus ou prompt devem ser identificadas como experimentos novos, com o gabarito já fechado.

## Conclusão

Para a configuração testada, a recomendação é manter a decomposição desligada por padrão. Com o corpus da Universidade Lúmen e `top_k=5`, os quatro braços recuperaram todas as partes de **12 das 16 perguntas compostas**. A decomposição melhorou a posição de alguns trechos relevantes e manteve a cobertura. Nas perguntas compostas, o modo adaptativo exigiu uma chamada adicional ao modelo de linguagem por consulta e elevou o tempo mediano de recuperação de **46 ms para 973 ms**. Diante desse custo, o ganho de posição não justificou a ativação para o objetivo medido de cobrir todas as partes.
