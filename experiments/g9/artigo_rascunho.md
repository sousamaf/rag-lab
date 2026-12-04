# Sentence Window com mesclagem de janelas: recuperar sentenças e entregar contexto

**Grupo G9:** Amanda Ribeiro, Allany Miguel, João Pedro Oliveira · **PR:** [#28](https://github.com/sousamaf/rag-lab/pull/28)

## 1. Introdução

**O que é RAG?** Um sistema de *Retrieval-Augmented Generation* responde a uma pergunta em
duas etapas. Primeiro, **recupera**, numa base de documentos dividida em trechos e indexada,
os trechos mais relacionados à pergunta, por busca lexical (TF-IDF, BM25) ou por similaridade
de vetores (embeddings). Depois, **gera** a resposta com um modelo de linguagem (LLM) que
recebe a pergunta e esses trechos como evidências, com a instrução de responder só com base
neles e citar as fontes. Assim, a resposta usa informação que o modelo não viu no treinamento,
e o leitor consegue conferir de onde ela veio.

**Qual é o propósito do módulo?** No RAG Lab, a ingestão divide cada documento em sentenças.
Sentenças curtas favorecem a busca, mas isoladas muitas vezes não bastam para responder:
expressões como "Esse intervalo" ou "Em vez disso" dependem da frase anterior. O Sentence
Window atua **depois da recuperação e do reranking e antes da compressão e da montagem do
contexto**: amplia cada sentença recuperada com suas vizinhas do mesmo documento, para que o
LLM receba o trecho com contexto suficiente.

**Como o módulo funciona?** A entrada é a lista ordenada de evidências, cada uma com documento
e posição `p`, e o raio `r`. Para cada evidência, o módulo lê no banco as sentenças de `p − r`
a `p + r` do mesmo documento e grava o resultado em `context_text`, sem alterar `text`. Na
implementação do grupo, a mesclagem olha só as `top_k` primeiras evidências, as mesmas que a
janela original enviaria ao LLM: quando duas janelas do mesmo documento se sobrepõem, a mais
bem ranqueada absorve a outra, até não haver sobreposição. O envelope registra quem absorveu
quem (`attributes.sentence_window.merged`). As vagas liberadas podem ficar vazias
(`refill: false`) ou ser preenchidas pelos próximos candidatos do ranking (`refill: true`). O
grupo também implementou um segmentador mais cuidadoso (`sentence-v2`) e a opção de limitar a
janela ao parágrafo.

**Qual é o problema investigado?** Na janela original, evidências vizinhas no ranking geram
janelas sobrepostas: a mesma sentença vai duas ou três vezes ao LLM e ocupa espaço que poderia
trazer outro trecho. A mesclagem tem dois efeitos possíveis, que o experimento separa: **tirar
a repetição** (sem reposição) e **mandar mais trechos** (com reposição). A pergunta: **mesclar
janelas sobrepostas, e repor as vagas liberadas, aumenta a cobertura dos trechos necessários à
resposta no contexto enviado ao LLM, em relação à janela original?**

## 2. Experimentos

**Execução.** Corpus autoral e fictício (Rede de Bibliotecas Comunitárias Ipê, 5 documentos) e
9 perguntas com gabarito revisado antes das execuções: 3 literais, 2 semânticas, 2 compostas e
2 sem resposta na base. Configuração comum: recuperador Embedding (`embeddinggemma:300m`), LLM
`llama3.2:3b` com temperatura 0, `top_k = 5`, raio 1. Commit `92c6f79`, 1 rodada por pergunta,
Intel Core i7-9750H com 16 GB de RAM e GPU NVIDIA GTX 1660 Ti (condições em
`experiments/g9/resultados/condicoes.txt`). As quatro configurações diferem em uma opção cada:

* **Ablação (`g9-desligado`)**: módulo desligado (bypass).
* **Baseline (`g9-referencia`)**: janela original, sem mesclagem.
* **Implementação (`g9-mesclagem`)**: mescla as `top_k` primeiras janelas; vagas vazias.
* **Com reposição (`g9-mesclagem-reposicao`)**: igual, com as vagas preenchidas pelo ranking.

**Métrica original: recall@k por trecho.** Fração dos trechos relevantes do gabarito presentes
no campo `text` das `k` evidências enviadas ao LLM. Ela não vê as vizinhas que o LLM recebeu,
trata igualmente frases essenciais e de apoio e penaliza a mesclagem: a evidência absorvida sai
da lista mesmo quando sua frase continua no contexto. Como apoio, medimos o recall@k da busca,
antes da janela, que deve ser igual em todas as configurações.

**Métrica modificada: cobertura ponderada do contexto.** Procura cada trecho do gabarito no
texto efetivamente enviado ao LLM (`context_text`) e dá peso 2 aos essenciais e peso 1 aos
complementares: Σ pesos encontrados / Σ pesos. Justificativa: o objetivo do módulo é colocar
no contexto o que a resposta precisa, e faltar uma frase essencial é mais grave do que faltar
uma de apoio.

| Configuração | recall@k original | recall@k da busca | Cobertura ponderada | Contexto (caract.) | Sentenças repetidas |
| --- | --- | --- | --- | --- | --- |
| g9-desligado (ablação) | 0,548 | 0,548 | 0,571 | 508 | 0,0 |
| g9-referencia (baseline) | 0,548 | 0,548 | 0,914 | 1124 | 2,4 |
| g9-mesclagem (implementação) | 0,405 | 0,548 | 0,914 | 911 | 0,0 |
| g9-mesclagem-reposicao | 0,405 | 0,548 | 0,914 | 1214 | 0,0 |

Médias de 1 rodada: recall e cobertura nas 7 perguntas com resposta; contexto e sentenças
repetidas por consulta nas 9 (`experiments/g9/resultados/tabelas.md`).

**Interpretação.** O caso C02 mostra o ponto cego da métrica original. As cinco evidências
recuperadas são do documento 03 (posições 7, 3, 4, 6 e 1). Na referência, as janelas se
sobrepõem: 6 sentenças repetidas em 1123 caracteres. Com a mesclagem, a evidência 03:7 absorveu
as outras quatro numa janela só (posições 0 a 8), com 616 caracteres e nenhuma repetição. O
recall@k original caiu de 0,667 para 0,333, porque "Cada reserva dura duas horas." (03:4) saiu
da lista de evidências. Mas a frase continuou no contexto: a cobertura ponderada ficou em 1,0
nas duas configurações, e a resposta do LLM trouxe os dois fatos esperados. A métrica
modificada mudou a leitura: o que a original registra como perda é só a mudança de formato da
lista. Já o efeito da janela aparece na L01: sem o módulo, faltava a frase de apoio que dá
sentido ao "Ele" de "Ele pode ser renovado..." (01:4); a cobertura foi 0,8 e o LLM disse não
ter evidências suficientes. Com a janela, a frase entrou como vizinha, a cobertura subiu para
1,0 e a resposta trouxe as duas renovações e os sete dias.

**Limitação.** Corpus pequeno e fictício, 9 perguntas, gabarito do próprio grupo, 1 rodada e
verificação do trecho por correspondência exata de texto. As métricas olham o contexto, não a
qualidade da resposta: na L03, a cobertura subiu de 0,333 para 1,0 com a janela, mas o LLM
repetiu a frase da resposta e ainda assim disse que não havia evidências suficientes. Além
disso, o corpus inteiro cabe no orçamento de contexto; em bases maiores, a mesclagem pode
tirar a prioridade de frases absorvidas.

**Conclusão.** A janela em si teve efeito: em relação ao módulo desligado, a cobertura
ponderada média subiu de 0,571 para 0,914 e foi maior em 6 das 7 perguntas com resposta, com um
contexto 2,2 vezes maior e 2,4 sentenças repetidas por consulta. A resposta à pergunta do
experimento é **não**: a mesclagem, com ou sem reposição, não aumentou a cobertura, que ficou
igual em todas as perguntas. Isso era esperado sem reposição, pois as frases enviadas são as
mesmas da referência. O ganho da mesclagem foi de eficiência: zero repetição e contexto 19%
menor (1124 → 911 caracteres) sem perder cobertura. A reposição mandou 33% mais texto que a
mesclagem (911 → 1214) sem acrescentar nenhum trecho relevante neste corpus. Nas duas
perguntas sem resposta, as quatro configurações disseram que a base não tinha a informação.
Recomendamos manter a janela e usar a mesclagem sem reposição. Com uma rodada e nove
perguntas, diferenças pequenas e os tempos do LLM não sustentam conclusões mais fortes.
