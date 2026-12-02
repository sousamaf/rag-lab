# Corpus e gabarito G3 — Universidade Lúmen

Corpus fictício e gabarito criados para avaliar a decomposição de perguntas no `rag-lab`. Os
textos foram escritos para o experimento do curso, sem dados pessoais ou trechos de terceiros.
As perguntas e anotações foram conferidas nos 12 documentos. A revisão e o fechamento do
gabarito ocorreram antes da primeira consulta.
O desenho do experimento segue o [guia de análise do G3](../../docs/g3-guia-analise.md) e a
[descrição da decomposição](../../docs/g3-decomposicao.md).

## Conteúdo

- `corpus/`: 12 documentos de texto puro, uma sentença por linha, incluindo o arboreto como
  tema alheio aos serviços acadêmicos.
- `perguntas_gabarito.yaml`: 30 perguntas, sendo 5 literais, 5 semânticas, 16 compostas e
  4 sem resposta. Duas das sem resposta são próximas ao tema e duas estão fora do domínio.
- `validar_corpus.py`: confere a segmentação real do ingestor e os rótulos do gabarito.
- `configs/`: quatro braços com somente Embedding ativo; `configs/bm25/` repete os quatro
  com somente BM25. Dentro de cada bateria as opções são iguais, exceto a configuração da
  decomposição.

Cada `partes` agrupa os trechos que sustentam **um fato pedido**. `relevantes` reúne todos os
trechos desses grupos. O rótulo `arquivo:posição` usa posição inicial zero. `deve_conter`
descreve o conteúdo que uma resposta sustentada deve comunicar; não é uma exigência de
correspondência literal de palavras. Em perguntas sem resposta, ele descreve a abstenção
esperada. Nenhuma saída do pipeline foi usada para construir o gabarito.

Os documentos contêm prazos, custos, capacidades e procedimentos parecidos para criar
distratores de recuperação. Os fatos de cada pergunta composta aparecem em pelo menos dois
documentos diferentes. O corpus deve ser ingerido sozinho em um banco dedicado, pois o banco
do projeto não separa coleções por experimento.

## Revisão do gabarito

As 16 perguntas compostas têm duas `partes`, uma para cada fato pedido. A primeira parte de
`C13` usa dois trechos: a regra de cancelamento e a data da primeira aula, necessárias para
deduzir o limite de 22 de março. Os demais fatos pedidos têm um trecho direto por parte.
Na tabela, `01:0` abrevia `01_calendario_matricula.md:0`, e assim por diante.

| Pergunta | Fato da primeira parte | Fato da segunda parte |
| --- | --- | --- |
| C01 | fim da matrícula regular (`01:0`) | prazo do trancamento (`02:0`) |
| C02 | prazo da matrícula tardia (`01:1`) | taxa da matrícula tardia (`02:1`) |
| C03 | pontuação mínima da bolsa (`03:0`) | distância mínima da residência (`08:0`) |
| C04 | fim da inscrição da bolsa (`03:1`) | fim da inscrição da residência (`08:1`) |
| C05 | prazo de empréstimo do livro (`04:0`) | antecedência da reserva de bancada (`05:0`) |
| C06 | limite de renovação do livro (`04:1`) | periodicidade do cartão de transporte (`10:0`) |
| C07 | carga mínima do estágio (`06:0`) | duração máxima do intercâmbio (`07:0`) |
| C08 | frequência dos relatórios de estágio (`06:1`) | prazo da revisão de nota (`11:0`) |
| C09 | fim do almoço (`09:0`) | saída do último ônibus (`10:1`) |
| C10 | preço da refeição comum (`09:1`) | preço para bolsista Prisma (`03:2`) |
| C11 | capacidade do Laboratório Íris (`05:1`) | vagas da residência (`08:2`) |
| C12 | supervisão do estágio (`06:2`) | aprovação do intercâmbio (`07:1`) |
| C13 | limite do cancelamento (`01:2`, `01:3`) | disponibilidade do certificado (`11:1`) |
| C14 | prazo da reativação (`02:2`) | nota mínima para aprovação (`11:2`) |
| C15 | prazo para evitar a cobrança do transporte (`10:2`) | multa do livro (`04:2`) |
| C16 | duração do treinamento de segurança (`05:2`) | custo da segunda via do cartão (`09:2`) |

As quatro perguntas sem resposta também foram conferidas no corpus inteiro:

| Pergunta | Motivo da abstenção |
| --- | --- |
| N01 | A bolsa Prisma tem prazo, requisitos e benefícios descritos, mas nenhuma taxa de inscrição informada. |
| N02 | O Laboratório Nuvem é citado, mas não há número de sessões obrigatórias de treinamento para acessá-lo. O treinamento descrito é do Laboratório Íris. |
| N03 | Não há dados de temperatura de Marte. |
| N04 | Não há receita de pão ou informação sobre a padaria mencionada. |

## Validação antes da ingestão

Na raiz do projeto, com as dependências instaladas:

```powershell
uv run python experiments/g3/validar_corpus.py
```

O script imprime o SHA-256 do gabarito após validar os rótulos. O hash final deve ser
registrado no manifesto da bateria antes de executar consultas. A validação automática confere
a estrutura e a existência dos trechos; a pertinência das anotações foi conferida na revisão
acima.

SHA-256 final do `perguntas_gabarito.yaml` (quebras de linha normalizadas para LF):
`3182862ae414d2922b21ad88c8cfbe141d02ed291b0e6bc80f130160363a2e28`.

## Configurações das baterias

Há uma bateria por recuperador: Embedding em `configs/` e BM25 em `configs/bm25/`, com os
mesmos nomes de arquivo. Só o recuperador ativo muda entre as duas; deixar os dois ligados
misturaria os efeitos. As quatro configurações de cada bateria usam `llama3.2:3b`, `embeddinggemma:300m`, temperatura zero,
`top_k: 5`, `candidate_k: 12` e até três subperguntas; nenhuma outra técnica está ativa.

| YAML | Decomposição | Perguntas simples |
| --- | --- | --- |
| `baseline.yaml` | desligada | busca original |
| `referencia.yaml` | `reference` | pode gerar subperguntas |
| `estruturada.yaml` | `structured`, sem `skip_simple` | o LLM retorna lista vazia quando julga a pergunta simples |
| `decomposicao.yaml` | `structured`, com `skip_simple` | a classificação simples impede a adição de subperguntas |

No modo `structured`, o prompt já pede lista vazia para perguntas simples. Portanto,
`estruturada.yaml` e `decomposicao.yaml` podem produzir buscas iguais com este modelo;
compará-los ainda mostra se o switch muda o comportamento observado.

`G3_DATABASE_URL` permite selecionar um banco exclusivo. Na ausência da variável, os YAMLs
apontam para `rag_g3` em `127.0.0.1:55432` com as credenciais didáticas do projeto. Antes da
ingestão e das consultas, confirme que o valor efetivo aponta para o banco dedicado ao corpus G3.
Os YAMLs também devem usar a mesma URL e o mesmo modelo de embeddings da ingestão, pois essa
identidade é verificada pela busca vetorial. O BM25 lê os mesmos trechos do banco e não chama
o modelo de embeddings.

## Coleta e avaliação

O Compose exclusivo em `experiments/g3/compose.yaml` publica PostgreSQL com pgvector na
porta local 55432 (5432 dentro do container), com volume próprio do G3. O experimento usa o
Ollama nativo já ativo em `127.0.0.1:11434`, com `llama3.2:3b` e `embeddinggemma:300m`.
O Compose não publica a API; a porta 8000 continua reservada ao projeto principal.

`rodar.py` usa apenas os arquivos do G3. Ele verifica se o banco contém exatamente os 127
trechos do corpus antes de consultar o modelo. Os registros brutos, o manifesto e cópias
efetivas dos YAMLs com credenciais ocultas são gravados em `data/results/g3/<run_id>/`, pasta
ignorada pelo Git. O manifesto contém hashes dos arquivos, commit, estado do checkout,
ambiente, modelos e digest do Ollama quando disponível, sem registrar senha do banco.
Erros de decomposição são salvos por pergunta; erro de
infraestrutura encerra a bateria depois de salvar o registro com falha.

O modo padrão `retrieval` omite apenas a geração da resposta final. A chamada do G3 ao LLM e
os embeddings continuam reais e são contados. `--mode full` também gera respostas e permite
avaliar fidelidade e citações manualmente. Para um piloto, rode IDs específicos:

```powershell
.\.venv\Scripts\python.exe experiments/g3/rodar.py --dry-run --ids C01
.\.venv\Scripts\python.exe -m rag_lab.cli --config experiments/g3/configs/baseline.yaml doctor
.\.venv\Scripts\python.exe -m rag_lab.cli --config experiments/g3/configs/baseline.yaml ingest experiments/g3/corpus
.\.venv\Scripts\python.exe experiments/g3/rodar.py --ids C01 L01 N01
.\.venv\Scripts\python.exe experiments/g3/rodar.py --retriever bm25 --ids C01 L01 N01
```

Quando o piloto estiver correto, execute `rodar.py` sem `--ids` para as 30 perguntas nas quatro
configurações, uma vez com `--retriever embedding` (padrão) e outra com `--retriever bm25`.
São 120 consultas por repetição e recuperador; o manifesto registra o recuperador em
`retriever`. Se uma execução parar, passe `--run-id` com o
identificador anterior e `--resume`; os hashes e o plano devem ser iguais. O coletor não apaga
resultados existentes.

Depois, avalie o diretório de execução escolhido:

```powershell
$runDir = "data/results/g3/COLE_O_RUN_ID_AQUI"
.\.venv\Scripts\python.exe experiments/g3/avaliar.py --run-dir $runDir
```

O avaliador cria `por_pergunta.csv`, `resumo.csv`, `comparacoes.csv` e `relatorio.md` em
`experiments/g3/results/<run_id>/`. Uma parte é coberta somente quando **todos** os trechos
anotados nela aparecem no top-k; essa regra evita contar C13 como correta quando falta a data
da primeira aula. Falhas são contadas à parte e recebem cobertura zero nas perguntas
respondíveis. Para uma bateria `full`, o avaliador também cria `revisao_humana.csv` com campos
para conferir fidelidade e citações; ele não atribui essas notas automaticamente.

A API do projeto usa a porta 8000, configurada no `.env` local. Os scripts do experimento
usam diretamente PostgreSQL e Ollama; não precisam da API em execução.

## Resultados

A análise e a interpretação estão em [analise.md](analise.md). As baterias oficiais rodaram em
2 de dezembro de 2026 a partir do commit `44e6532`, com a árvore limpa, no banco `rag_g3_lumen`
(`G3_DATABASE_URL=postgresql://rag:rag@127.0.0.1:5432/rag_g3_lumen`) e no Ollama 0.40.19 em
container com GPU:

| Pasta em `results/` | Conteúdo |
| --- | --- |
| `g3_oficial_embedding_20261202/` | Recuperação com Embedding, 120/120 consultas válidas |
| `g3_oficial_bm25_20261202/` | Recuperação com BM25, 120/120 consultas válidas |
| `g3_geracao_amostra_20261202/` | Amostra `full` de 24 respostas; 7 notas manuais mantidas, 17 pendentes |
| `g3_geracao_amostra_20261201/` | Amostra `full` anterior, com Ollama nativo, revisada à mão nas 24 respostas |

Os envelopes e os manifestos estão em `data/results/g3/<run_id>/`, ignorado pelo Git.

Ao reexecutar `avaliar.py` para uma bateria `full`, as notas humanas existentes são preservadas
somente quando a resposta e as fontes daquela linha continuam iguais. Se elas mudarem, a linha
volta sem nota para exigir uma nova revisão. Para levar as notas de uma amostra para outra,
copie o `revisao_humana.csv` para a pasta nova antes de avaliar.

## Divergências e limitações

| Item | Previsto | Feito |
| --- | --- | --- |
| Commit da bateria oficial | Rodar de um commit limpo que esteja no histórico | A primeira bateria (1º/12) registrava `90b1a88`, reescrito antes do push. Ela foi substituída pelas baterias de 2/12, do commit publicado `44e6532`, com a mesma cobertura em todas as perguntas |
| Gabarito fechado antes da coleta | Registrado em commit anterior ao da primeira execução | Corpus, gabarito, coletor e resultados entraram no mesmo commit; o fechamento prévio é declarado, mas o histórico não o comprova. O hash do gabarito está nos manifestos |
| Recuperadores | Uma bateria com Embedding e outra com BM25 | Feito em 2/12 (`configs/bm25/`, `--retriever bm25`) |
| Ambiente do modelo | Mesmo Ollama em todas as coletas | A coleta de 1º/12 usou o Ollama nativo e a de 2/12, o container `ollama/ollama:0.40.19`. A cobertura não mudou; o texto livre da `referencia` e as respostas finais mudaram |
| Revisão humana da geração | Todas as respostas da amostra revisadas | A amostra de 1º/12 está revisada. Na de 2/12, 17 das 24 respostas mudaram de texto e estão **pendentes** em `results/g3_geracao_amostra_20261202/revisao_humana.csv` |
| Pilotos e coletas repetidas | — | Só as baterias oficiais e as amostras `full` ficam versionadas; pilotos e coletas substituídas foram removidos de `results/` |

Para repetir as baterias, use um commit publicado e a árvore limpa:

```powershell
git status --porcelain   # precisa sair vazio
.\.venv\Scripts\python.exe experiments/g3/validar_corpus.py
.\.venv\Scripts\python.exe experiments/g3/rodar.py --retriever embedding --run-id g3_oficial_embedding_AAAAMMDD
.\.venv\Scripts\python.exe experiments/g3/rodar.py --retriever bm25 --run-id g3_oficial_bm25_AAAAMMDD
.\.venv\Scripts\python.exe experiments/g3/avaliar.py --run-dir data/results/g3/g3_oficial_embedding_AAAAMMDD
.\.venv\Scripts\python.exe experiments/g3/avaliar.py --run-dir data/results/g3/g3_oficial_bm25_AAAAMMDD
```

Com `temperature: 0` e o mesmo ambiente do modelo, a recuperação deve repetir as métricas de
qualidade; só os tempos variam.
