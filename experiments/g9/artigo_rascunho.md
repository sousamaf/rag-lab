# Sentence Window com mesclagem de janelas: recuperar sentenças e entregar contexto

**Grupo G9:** Amanda Ribeiro, Allany Miguel, João Pedro Oliveira · **PR:** [#28](https://github.com/sousamaf/rag-lab/pull/28)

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
sem alterar `text`. Na implementação do grupo, a mesclagem olha só as `top_k` primeiras
evidências, as mesmas que a janela original enviaria ao LLM. Quando duas delas são do mesmo
documento e têm janelas que se sobrepõem, a mais bem ranqueada absorve a outra numa única
janela contínua. Isso se repete até não haver sobreposição, e o envelope registra quem
absorveu quem (`attributes.sentence_window.merged`). Saída: menos evidências e nenhuma
sentença repetida. As vagas liberadas podem ficar vazias (`refill: false`), e então o LLM
recebe as mesmas frases da janela original, sem repetição. Ou podem ser preenchidas pelos
próximos candidatos do ranking (`refill: true`), pulando os que se cruzam com uma janela já
presente (`attributes.sentence_window.skipped`). O grupo também implementou um segmentador
mais cuidadoso (`sentence-v2`: títulos como metadado, abreviações, parágrafos) e a opção de
limitar a janela ao parágrafo.

**Qual é o problema investigado?** Na janela original, evidências vizinhas no ranking geram
janelas sobrepostas. A mesma sentença é enviada duas ou três vezes ao LLM e ocupa vagas e
caracteres do contexto que poderiam trazer outro trecho relevante. A mesclagem tem dois
efeitos possíveis, que o experimento separa: **tirar a repetição** (sem reposição) e **mandar
mais trechos** (com reposição). A pergunta do experimento: **mesclar janelas sobrepostas, e
repor as vagas liberadas, aumenta a cobertura dos trechos necessários à resposta no contexto
enviado ao LLM, em relação à janela original, mantendo raio, corpus, perguntas e modelos
constantes?**

## 2. Experimentos

**Execução.** Corpus autoral e fictício (Rede de Bibliotecas Comunitárias Ipê, 5 documentos)
e 9 perguntas com gabarito escrito antes das execuções: 3 literais, 2 semânticas,
2 compostas e 2 sem resposta na base. Configuração comum: recuperador Embedding
(`embeddinggemma:300m`), LLM `llama3.2:3b` com temperatura 0, `top_k = 5`, raio 1. Commit
`92c6f79`, YAMLs `config/g9-desligado.yaml`, `config/g9-referencia.yaml`, `config/g9-mesclagem.yaml` e
`config/g9-mesclagem-reposicao.yaml`, 1 rodada por pergunta, hardware `Intel Core i7-9750H,
16 GB de RAM, NVIDIA GTX 1660 Ti 6 GB (modelos 100% na GPU)` (ver
`experiments/g9/resultados/condicoes.txt`).

* **Ablação (`g9-desligado`)**: Sentence Window desligado (bypass); mede o efeito da própria janela.
* **Baseline (`g9-referencia`)**: janela original, sem mesclagem (`merge_overlaps: false`).
* **Implementação (`g9-mesclagem`)**: a mesma janela, mesclando as `top_k` primeiras
  evidências (`merge_overlaps: true`, `refill: false`). Mede o efeito de tirar a repetição.
* **Implementação com reposição (`g9-mesclagem-reposicao`)**: igual à anterior, com as vagas
  preenchidas pelo ranking (`refill: true`). Mede o efeito de mandar mais trechos.

**Métrica original: recall@k por trecho.** Fração dos trechos relevantes do gabarito que
aparecem no campo `text` das `k` evidências finais enviadas ao LLM. Ela não capta o que o LLM
recebeu de fato (a janela), trata igualmente frases essenciais e de apoio e penaliza a
mesclagem, porque a evidência absorvida sai da lista mesmo quando sua frase continua no
contexto. Como apoio, o `avaliar.py` mede também o recall@k nos `k` primeiros candidatos da
busca, antes da janela, que deve ser igual em todas as configurações.

**Métrica modificada: cobertura ponderada do contexto.** Procura cada trecho do gabarito no
`context_text` enviado ao LLM e dá peso 2 aos trechos essenciais e peso 1 aos
complementares: Σ pesos encontrados / Σ pesos. Justificativa: o objetivo do módulo é colocar
no contexto o que a resposta precisa, e faltar uma frase essencial é mais grave do que faltar
uma frase de apoio.

| Configuração | recall@k original | recall@k da busca | Cobertura ponderada | Contexto | Sentenças repetidas |
| --- | --- | --- | --- | --- | --- |
| g9-desligado (ablação) | 0,548 | 0,548 | 0,571 | 508 | 0,0 |
| g9-referencia (baseline) | 0,548 | 0,548 | 0,914 | 1124 | 2,4 |
| g9-mesclagem (implementação) | 0,405 | 0,548 | 0,914 | 911 | 0,0 |
| g9-mesclagem-reposicao (com reposição) | 0,405 | 0,548 | 0,914 | 1214 | 0,0 |

Médias de 1 rodada: recall e cobertura nas 7 perguntas com resposta; contexto (caracteres) e
sentenças repetidas por consulta nas 9 (`experiments/g9/resultados/tabelas.md`).

_(Opcional, se couber: tabela da variação de raio 0–3 e da segmentação v1 × v2, de `tabelas.md`.)_

<!-- RASCUNHO DO CLAUDE: o grupo deve revisar -->
**Interpretação.** *(a) O ponto cego da métrica original (C02).* As cinco evidências
recuperadas são do documento 03 (posições 7, 3, 4, 6 e 1). Na referência, as janelas se
sobrepõem: 6 sentenças repetidas em 1123 caracteres. Com a mesclagem, a evidência 03:7
absorveu as outras quatro numa janela só (posições 0 a 8): 616 caracteres, sem repetição. O
recall@k original caiu de 0,667 para 0,333, porque "Cada reserva dura duas horas." (03:4) saiu
da lista de evidências. Mas a frase continuou no contexto: a cobertura ponderada ficou em 1,0
nas duas, e a resposta do LLM com mesclagem trouxe os dois fatos esperados (duas horas; uma
hora seguida, cedendo o lugar se houver fila). O recall@k da busca foi 0,667 nas quatro
configurações. A métrica modificada mudou a leitura: o que a original registra como perda é
só a mudança de formato da lista.

*(b) A janela trouxe a frase vizinha necessária (L01).* Sem o módulo, as duas frases
essenciais já estavam no contexto (01:5 e 01:6), mas faltava a frase de apoio "O prazo padrão
de empréstimo é de 14 dias corridos." (01:4), a que dá sentido ao "Ele" de "Ele pode ser
renovado...". A cobertura foi 0,8, e o LLM disse que não havia evidências suficientes, embora em seguida
mencionasse "duas vezes" e citasse um prazo de cinco dias (o dos livros didáticos). Com
a janela (referência), a 01:4 entrou como vizinha, a cobertura subiu para 1,0 e a resposta
trouxe as duas renovações e os sete dias por renovação. É uma rodada só: a melhora é
compatível com a hipótese do antecedente, mas não a prova. Em sentido contrário, na L03 a
cobertura subiu de 0,333 para 1,0 com a janela; nas três configurações com janela, o LLM
repetiu a frase da resposta ("o intervalo existe para que a equipe confira os dados") e ainda
assim disse que não havia evidências suficientes.

**Limitação.** Corpus pequeno e fictício (5 documentos, 9 perguntas), gabarito do próprio
grupo e verificação do trecho por correspondência exata de texto. As métricas olham o
contexto, não a qualidade da resposta: o LLM pode receber o trecho certo e ainda assim
responder errado. O recall@k da busca é igual em todas as configurações por construção; o
recall@k original e a cobertura ponderada distinguem as implementações. Sem reposição, o LLM
recebe menos fontes que o `top_k`. Em bases maiores, com orçamento apertado, a mesclagem pode
tirar a prioridade de frases absorvidas. Com temperatura 0 a variação é pequena, mas não é nula.

<!-- RASCUNHO DO CLAUDE: o grupo deve revisar -->
**Conclusão.** A janela em si teve efeito: em relação ao módulo desligado, a cobertura
ponderada média subiu de 0,571 para 0,914 e foi maior em 6 das 7 perguntas com resposta (na
C01 ficou igual, em 1,0), com um contexto 2,2 vezes maior e 2,4 sentenças repetidas por
consulta. A resposta à pergunta do experimento é **não**: a mesclagem, com ou sem reposição,
não aumentou a cobertura em relação à janela original. Ela ficou igual em todas as perguntas.
Isso era esperado: sem reposição, a mesclagem envia as mesmas frases da referência, só que sem
repetição. O ganho a medir era de eficiência. O ganho da mesclagem foi de eficiência: zero repetição e contexto 19% menor (1124 → 911
caracteres) sem perder cobertura. A reposição mandou 33% mais texto que a mesclagem
(911 → 1214) sem acrescentar nenhum trecho relevante neste corpus. Nas duas perguntas sem
resposta, as quatro configurações disseram que a base não tinha a informação. Recomendamos
manter a janela e usar a mesclagem sem reposição. Com uma rodada, nove perguntas e um corpus
pequeno, os tempos do LLM e diferenças pequenas não sustentam conclusão; e a cobertura não
garante uma resposta melhor (L03).
