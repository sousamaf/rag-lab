# G2 · HyDE — Análise do experimento

Rodada `20261203T221653Z-e376d41c` (cópia em [`resultados/`](resultados/)). Desenho,
métricas e instruções em [`README.md`](README.md).

## Condições registradas

| Item | Valor |
|---|---|
| Commit | `4e97ff3` (o processo carregou `c22128e`; entre os dois só houve formatação do ruff e testes, sem mudança de comportamento) |
| YAMLs | `configs/b0_pergunta.yaml` (sha256 `f0e64069…`) · `configs/h1_hyde.yaml` (sha256 `1dba8cc4…`); diferem só em `modules.hyde` |
| LLM | `llama3.2:3b`, temperatura 0, digest `a80c4f17…` |
| Embeddings | `embeddinggemma:300m`, 768 dimensões, digest `85462619…` |
| Corpus/gabarito | G7: 12 documentos, 135 trechos, 24 perguntas (18 com resposta, 6 sem resposta) |
| Execução | 3 repetições por pergunta e configuração · `candidate_k = 12` · geração em stub |
| Hardware | Windows 11, Intel Core de 11ª geração, GPU GTX 1650 (4 GB) com Ollama local |
| Ablação | trace: HyDE `bypass` nas 72 consultas do B0 e `executed` nas 72 do H1 |

## Tabela principal (k = 5, média das 18 perguntas com resposta × 3 repetições)

| Configuração | recall@5 (original) | nDCG@5 graduado (modificada) | MRR | hit@1 |
|---|---|---|---|---|
| B0 — só a pergunta | 0,954 | 0,867 | 0,889 | 0,778 |
| H1 — pergunta + HyDE | **0,981** | 0,871 | 0,898 | 0,815 |
| Δ H1 − B0 | +0,028 | **+0,004** | +0,009 | +0,037 |
| HDOC — só o documento (diagnóstico) | 0,944 | 0,862 | 0,917 | 0,852 |

Por perfil (nDCG@5): literal 0,928 → 0,922 · **semântica 0,799 → 0,712** ·
**composta 0,873 → 0,978**. O recall@5 só muda na composta (0,917 → 1,000).

## Leitura com a métrica original

Pelo recall@5, o HyDE melhora um pouco (+0,028) e nunca piora: em nenhuma das 18
perguntas H1 tem recall@5 menor que B0. Isso vem de **uma única pergunta**, C04, em que o
segundo trecho essencial estava na 6ª posição do B0 e sobe para a 1ª no H1. A leitura
seria “o HyDE ajuda ou, no pior caso, é neutro”.

## Leitura com a métrica modificada

O recall@5 trata os trechos como iguais e não vê a ordem dentro do top-5. O nDCG@5
graduado dá peso 2 aos trechos essenciais e desconta pela posição, o que importa no
nosso pipeline: as fontes são numeradas na ordem do ranking, o orçamento de contexto
corta do fim e um modelo de 3B tende a se apoiar nas primeiras evidências.

Com ela, o ganho médio praticamente desaparece (+0,004) e **em 9 das 18 perguntas a
métrica modificada aponta uma direção que o recall@5 não mostra** (T8): o recall não muda
e o nDCG muda. Em 7 delas o HyDE **piora** a ordem (L03, L04, S01, S03, S04, S05, S06) e
em 2 melhora (S02, C03). O efeito se concentra por perfil: o HyDE empurra para baixo os
trechos certos nas perguntas **semânticas** (−0,087) e os puxa para cima nas
**compostas** (+0,105). A média esconde dois efeitos opostos.

A modificação mudou a conclusão: de “o HyDE ajuda” para “o HyDE troca ordem boa por
ordem ruim conforme o tipo de pergunta e, na média, empata”.

## Caso concreto 1 — S06 (o HyDE piora e o recall@5 não vê)

> *Por qual motivo as equipes de teste são impedidas de adotar os próprios textos
> produzidos pelo assistente automatizado como padrão de resposta correta?*

Trecho essencial: `08_auditoria_conformidade.md`, trecho 7 (norma POL-AUD-03).

| Posição | B0 (só a pergunta) | H1 (pergunta + HyDE) |
|---|---|---|
| 1 | **08_auditoria · 7** (0,472) | 11_deploy_configuracao · 6 (**0,506**) |
| 2 | 08_auditoria · 10 (0,430) | **08_auditoria · 7** (0,472) |
| 3 | 11_deploy_configuracao · 6 (0,401) | 08_auditoria · 10 (0,430) |

Documento gerado (repetição 1): *“…os textos gerados pelo assistente podem não ser
perfeitamente precisos ou naturais… podem ser vistos como uma violação de direitos
autorais…”*. O LLM não conhece a norma interna e inventou uma justificativa genérica
sobre “textos gerados”. Esse vocabulário aproxima o vetor do distrator
`11_deploy_configuracao · 6` (“o módulo de geração de documento hipotético só é aceito
quando…”), cujo cosseno sobe de 0,401 (pergunta) para 0,506 (documento). Como
`add_ranking` guarda o **maior** cosseno, o distrator passa à frente do trecho certo.
recall@5 = 1,00 nas duas configurações; nDCG@5 cai de **1,00 para 0,63** (média das 3 repetições).

## Caso concreto 2 — C04 (o HyDE ajuda, mesmo com conteúdo errado)

> *Como a assinatura de compatibilidade vetorial é calculada no aurora-vectordb e quais
> mudanças de configuração obrigam o operador a reingerir toda a coleção?*

O documento hipotético erra o conteúdo (*“calculada utilizando a fórmula de
compatibilidade vetorial… com base nas coordenadas dos vetores”*; o correto é um resumo
SHA-256), mas repete a forma declarativa *“A assinatura de compatibilidade vetorial é
calculada…”*, que é exatamente a abertura do trecho essencial. O trecho sobe da 6ª
posição (fora do top-5) para a 1ª (cosseno 0,687). recall@5 0,50 → 1,00; nDCG@5
0,39 → 0,92. Aqui o HyDE funciona como prometido: ajuda pela **forma** do texto, não
pelos fatos.

## Outros achados

- **Fatos inventados são comuns, mas nem sempre atrapalham.** Em L01 o documento afirma
  “30 minutos” (o corpus diz 18) e mesmo assim os dois trechos certos ficam em 1º e 2º.
  Na pergunta literal, os códigos (POL-SEG-09, SEC-LCK-301) ancoram a busca.
- **Quem domina o topo:** em média, 50% dos trechos do top-5 do H1 têm o cosseno vindo do
  documento hipotético, não da pergunta. Documento × trecho é uma comparação entre textos
  de mesma forma, e por isso costuma dar cossenos maiores que pergunta × trecho; com a
  união pelo máximo, o documento tende a decidir a ordem.
- **Só o documento (HDOC)** tem o melhor hit@1 (0,852), mas perde recall@5 (0,944) e
  recall@10 (0,972): manter a pergunta no H1 funciona como rede de segurança.
- **Perguntas sem resposta:** o score do 1º resultado não mudou no H1 (0,428 nos dois): o
  documento hipotético nunca superou a pergunta nessas consultas. O HyDE não atrapalhou
  um eventual limiar de “não sei”.
- **Variabilidade:** mesmo com temperatura 0, 14 das 24 perguntas tiveram dois
  documentos hipotéticos diferentes em 3 repetições. O B0 é determinístico (mesmo
  resultado nas 3); o nDCG@5 do H1 variou de 0,858 a 0,878 entre repetições, uma faixa
  maior que o ganho médio de +0,004.
- **Custo:** +1 chamada ao LLM e +1 vetorização por consulta. Mediana de **4,19 s** no
  módulo HyDE, contra 0,07 s do Embedding no B0 (o Embedding do H1 também subiu para
  0,29 s, com dois textos e troca de modelo na GPU de 4 GB).

## Conclusão que os dados sustentam

Neste corpus, o HyDE com `llama3.2:3b` não justifica o custo como configuração padrão:
ganha 0,028 de recall@5 por causa de uma pergunta, empata no nDCG@5 graduado e
acrescenta cerca de 4 s por consulta. O ganho aparece nas perguntas compostas e o
prejuízo nas semânticas, em que o LLM, sem conhecer as normas internas do corpus,
escreve justificativas genéricas que atraem distratores. Faz sentido testá-lo onde a
pergunta é muito diferente, na forma, dos documentos, e com um LLM que conheça o domínio.

## Limitações

- Corpus pequeno e fictício (18 perguntas com resposta): uma pergunta move o recall@5
  médio em 0,028 a 0,056. Os resultados indicam tendência, não generalizam.
- Gabarito do G7 marcado como `pendente_validacao_humana`; só 2 dos 45 trechos são
  complementares, então o nDCG graduado se apoia mais no desconto por posição que no
  peso por essencialidade.
- Um único LLM (3B) gerou os documentos; um modelo maior escreveria documentos mais
  plausíveis, para o bem ou para o mal.
- A geração final foi desligada: não medimos fidelidade nem citações da resposta.
- Latências medidas numa GPU de notebook com dois modelos disputando 4 GB de VRAM.
