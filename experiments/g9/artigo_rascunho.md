# Sentence Window com mesclagem de janelas: recuperar sentenças e entregar contexto

**Grupo G9:** Amanda Ribeiro, Allany Miguel, João Pedro Oliveira · **PR:** _(colocar o link)_

> RASCUNHO. Os campos `___` só podem ser preenchidos depois de rodar
> `experiments/g9/rodar.sh` e `avaliar.py`. Não inventem números. Revisem o texto e cortem
> o que passar de 2 páginas.

## 1. Introdução

**O que é RAG?** Um sistema de *Retrieval-Augmented Generation* responde a uma pergunta em
duas etapas. Primeiro, ele **recupera**, numa base de documentos previamente dividida em
trechos e indexada, os trechos mais relacionados à pergunta, por busca lexical (TF-IDF, BM25)
ou por similaridade de vetores (embeddings). Depois, ele **gera** a resposta com um modelo de
linguagem que recebe a pergunta e esses trechos como evidências, com a instrução de responder
só com base neles e citar as fontes. Assim, a resposta pode usar informação que o modelo não
viu no treinamento, e o leitor consegue conferir de onde ela veio.

**Qual é o propósito do módulo?** No RAG Lab, a ingestão divide cada documento em sentenças.
Sentenças curtas favorecem a busca, mas isoladas muitas vezes não bastam para responder:
pronomes e expressões como "Esse intervalo" ou "Em vez disso" dependem da frase anterior. O
Sentence Window atua **depois da recuperação e do reranking e antes da compressão e da
montagem do contexto**. Ele amplia cada sentença recuperada com suas vizinhas do mesmo
documento, para que o LLM receba o trecho com contexto suficiente.

**Como o módulo funciona?** Entrada: a lista ordenada de evidências, cada uma com documento e
posição da sentença, e o raio `r`. Para cada evidência, o módulo busca no banco as sentenças
das posições `p − r` a `p + r` do mesmo documento e grava o resultado em `context_text`,
sem alterar `text`. Na implementação do grupo, quando duas evidências do mesmo documento têm
janelas que se sobrepõem, a mais bem ranqueada absorve a outra numa única janela contínua.
Isso se repete até não haver sobreposição, e o envelope registra quem absorveu quem
(`attributes.sentence_window.merged`). Saída: menos evidências, sem sentenças repetidas,
o que libera vagas do `top_k` para outros trechos. O grupo também implementou um segmentador
mais cuidadoso (`sentence-v2`: títulos como metadado, abreviações, parágrafos) e a opção de
limitar a janela ao parágrafo.

**Qual é o problema investigado?** Na janela original, evidências vizinhas no ranking geram
janelas sobrepostas. A mesma sentença é enviada duas ou três vezes ao LLM e ocupa vagas e
caracteres do contexto que poderiam trazer outro trecho relevante. A pergunta do experimento:
**mesclar janelas sobrepostas aumenta a cobertura dos trechos necessários à resposta no
contexto enviado ao LLM, em relação à janela original, mantendo raio, corpus, perguntas e
modelos constantes?**

## 2. Experimentos

**Execução.** Corpus autoral e fictício (Rede de Bibliotecas Comunitárias Ipê, 5 documentos)
e 9 perguntas com gabarito escrito antes das execuções: 3 literais, 2 semânticas,
2 compostas e 2 sem resposta na base. Configuração comum: recuperador Embedding
(`embeddinggemma:300m`), LLM `llama3.2:3b` com temperatura 0, `top_k = 5`, raio 1. Commit
`___`, YAMLs `config/g9-referencia.yaml` e `config/g9-mesclagem.yaml`, ___ rodadas por
pergunta, hardware `___` (ver `condicoes.txt`).

* **Baseline (`g9-referencia`)**: janela original, sem mesclagem (`merge_overlaps: false`).
* **Implementação (`g9-mesclagem`)**: a mesma janela com mesclagem (`merge_overlaps: true`).

**Métrica original: recall@k por trecho.** Fração dos trechos relevantes do gabarito que
aparecem entre as `k` evidências recuperadas (campo `text`). Ela mede a recuperação, mas não
capta o que o LLM recebeu de fato (a janela), trata igualmente frases essenciais e de apoio e
penaliza a mesclagem, porque a evidência absorvida sai da lista mesmo quando sua frase
continua no contexto.

**Métrica modificada: cobertura ponderada do contexto.** Procura cada trecho do gabarito no
`context_text` enviado ao LLM e dá peso 2 aos trechos essenciais e peso 1 aos
complementares: Σ pesos encontrados / Σ pesos. Justificativa: o objetivo do módulo é colocar
no contexto o que a resposta precisa, e faltar uma frase essencial é mais grave do que faltar
uma frase de apoio.

| Configuração | recall@k (original) | Cobertura ponderada (modificada) | Contexto (caract.) | Sentenças repetidas |
| --- | --- | --- | --- | --- |
| g9-referencia (baseline) | ___ | ___ | ___ | ___ |
| g9-mesclagem (implementação) | ___ | ___ | ___ | ___ |

_(Opcional, se couber: tabela da variação de raio 0–3 e da segmentação v1 × v2, de `tabelas.md`.)_

**Interpretação.** _(Escolher uma pergunta em `metricas.csv`. Boas candidatas: L01, L02 ou
C02, em que os trechos relevantes são vizinhos. Mostrar as posições recuperadas, quem absorveu
quem em `merged`, o valor das duas métricas e a resposta do LLM nas duas configurações. Dizer
se a métrica modificada mudou a leitura. Exemplo de frase, se os dados confirmarem: "Em L01,
o recall@k caiu de ___ para ___ porque as evidências 01:5 e 01:4 foram absorvidas por 01:6,
mas a cobertura ponderada permaneceu ___, porque as três frases continuaram no contexto. As
vagas liberadas trouxeram ___.")_

**Limitação.** Corpus pequeno e fictício (5 documentos, 9 perguntas), gabarito do próprio
grupo e verificação do trecho por correspondência exata de texto. As métricas olham o
contexto, não a qualidade da resposta: o LLM pode receber o trecho certo e ainda assim
responder errado. Com temperatura 0 a variação é pequena, mas não é nula.

**Conclusão.** _(Só o que os dados sustentam. Um resultado igual ou pior que o baseline também
vale nota máxima se for bem explicado.)_
