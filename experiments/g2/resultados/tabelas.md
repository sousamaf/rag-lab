# G2 · Resultados (20261203T221653Z-e376d41c)

Commit `4e97ff3f9ff92682ec2c190ec10bccb1cf5dbf07` · LLM `llama3.2:3b` · embeddings `embeddinggemma:300m` · 24 perguntas · 135 trechos · candidate_k=12 · 3 repetições

B0 = só a pergunta · H1 = pergunta + documento hipotético (HyDE no pipeline) · HDOC = diagnóstico, só o documento hipotético

## T1 · Tabela principal (k = 5)

| Configuração | recall@5 (original) | nDCG@5 graduado (modificada) | MRR | hit@1 |
|---|---|---|---|---|
| B0 | 0.954 | 0.867 | 0.889 | 0.778 |
| H1 | 0.981 | 0.871 | 0.898 | 0.815 |
| HDOC | 0.944 | 0.862 | 0.917 | 0.852 |
| Δ H1−B0 | +0.028 | +0.004 | +0.009 | +0.037 |
| Δ HDOC−B0 | -0.009 | -0.005 | +0.028 | +0.074 |

## T2 · recall@k e nDCG@k por corte

| k | B0 recall | H1 recall | HDOC recall | B0 nDCG | H1 nDCG | HDOC nDCG |
|---|---|---|---|---|---|---|
| 1 | 0.435 | 0.444 | 0.463 | 0.750 | 0.787 | 0.824 |
| 3 | 0.889 | 0.852 | 0.861 | 0.831 | 0.805 | 0.821 |
| 5 | 0.954 | 0.981 | 0.944 | 0.867 | 0.871 | 0.862 |
| 10 | 1.000 | 1.000 | 0.972 | 0.890 | 0.880 | 0.875 |

## T3 · Por perfil (recall@5 · nDCG@5)

| Perfil | B0 r@5 | H1 r@5 | HDOC r@5 | B0 nDCG@5 | H1 nDCG@5 | HDOC nDCG@5 |
|---|---|---|---|---|---|---|
| literal | 1.000 | 1.000 | 0.972 | 0.928 | 0.922 | 0.939 |
| semantica | 0.944 | 0.944 | 0.944 | 0.799 | 0.712 | 0.712 |
| composta | 0.917 | 1.000 | 0.917 | 0.873 | 0.978 | 0.936 |

## T4 · Score do 1º resultado (com × sem resposta na base)

| Configuração | com resposta | sem resposta | diferença |
|---|---|---|---|
| B0 | 0.604 | 0.428 | +0.177 |
| H1 | 0.631 | 0.428 | +0.203 |
| HDOC | 0.625 | 0.407 | +0.219 |

## T5 · Custo da preparação da consulta (mediana por consulta)

| Configuração | HyDE (ms) | Embedding (ms) | fração do top-5 vinda do doc. hipotético |
|---|---|---|---|
| B0 | 0.0 | 70.5 | — |
| H1 | 4190.0 | 289.4 | 0.50 |
| HDOC | — | — | — |

## T6 · Variabilidade entre repetições (recall@5 · nDCG@5 · MRR)

| Configuração | Repetição | recall@5 | nDCG@5 | MRR |
|---|---|---|---|---|
| B0 | 1 | 0.954 | 0.867 | 0.889 |
| B0 | 2 | 0.954 | 0.867 | 0.889 |
| B0 | 3 | 0.954 | 0.867 | 0.889 |
| H1 | 1 | 0.981 | 0.858 | 0.880 |
| H1 | 2 | 0.981 | 0.876 | 0.907 |
| H1 | 3 | 0.981 | 0.878 | 0.907 |
| HDOC | 1 | 0.954 | 0.846 | 0.880 |
| HDOC | 2 | 0.954 | 0.877 | 0.935 |
| HDOC | 3 | 0.926 | 0.863 | 0.935 |

## T7 · Por pergunta (média das repetições)

| Pergunta | Perfil | B0 r@5 | B0 nDCG@5 | B0 1ª pos. | H1 r@5 | H1 nDCG@5 | H1 1ª pos. | HDOC r@5 | HDOC nDCG@5 | HDOC 1ª pos. |
|---|---|---|---|---|---|---|---|---|---|---|
| L01 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L02 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L03 | literal | 1.00 | 0.88 | 1 | 1.00 | 0.87 | 1 | 0.83 | 0.82 | 1 |
| L04 | literal | 1.00 | 0.69 | 2 | 1.00 | 0.67 | 2 | 1.00 | 0.82 | 2 |
| L05 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L06 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| S01 | semantica | 0.67 | 0.53 | 1 | 0.67 | 0.47 | 1 | 0.67 | 0.47 | 1 |
| S02 | semantica | 1.00 | 0.63 | 2 | 1.00 | 0.88 | 2 | 1.00 | 0.88 | 2 |
| S03 | semantica | 1.00 | 0.63 | 2 | 1.00 | 0.50 | 3 | 1.00 | 0.50 | 3 |
| S04 | semantica | 1.00 | 1.00 | 1 | 1.00 | 0.93 | 1 | 1.00 | 0.93 | 1 |
| S05 | semantica | 1.00 | 1.00 | 1 | 1.00 | 0.86 | 1 | 1.00 | 0.86 | 1 |
| S06 | semantica | 1.00 | 1.00 | 1 | 1.00 | 0.63 | 2 | 1.00 | 0.63 | 2 |
| C01 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C02 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C03 | composta | 1.00 | 0.85 | 1 | 1.00 | 0.95 | 1 | 1.00 | 1.00 | 1 |
| C04 | composta | 0.50 | 0.39 | 2 | 1.00 | 0.92 | 1 | 0.50 | 0.61 | 1 |
| C05 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C06 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |

## T8 · Perguntas em que a métrica modificada muda a leitura

**H1 × B0:** L03 (Δrecall@5 +0.000, Δ nDCG@5 -0.009), L04 (Δrecall@5 +0.000, Δ nDCG@5 -0.028), S01 (Δrecall@5 +0.000, Δ nDCG@5 -0.060), S02 (Δrecall@5 +0.000, Δ nDCG@5 +0.246), S03 (Δrecall@5 +0.000, Δ nDCG@5 -0.131), S04 (Δrecall@5 +0.000, Δ nDCG@5 -0.067), S05 (Δrecall@5 +0.000, Δ nDCG@5 -0.141), S06 (Δrecall@5 +0.000, Δ nDCG@5 -0.369), C03 (Δrecall@5 +0.000, Δ nDCG@5 +0.094)

**HDOC × B0:** L04 (Δrecall@5 +0.000, Δ nDCG@5 +0.122), S01 (Δrecall@5 +0.000, Δ nDCG@5 -0.060), S02 (Δrecall@5 +0.000, Δ nDCG@5 +0.246), S03 (Δrecall@5 +0.000, Δ nDCG@5 -0.131), S04 (Δrecall@5 +0.000, Δ nDCG@5 -0.067), S05 (Δrecall@5 +0.000, Δ nDCG@5 -0.141), S06 (Δrecall@5 +0.000, Δ nDCG@5 -0.369), C03 (Δrecall@5 +0.000, Δ nDCG@5 +0.147), C04 (Δrecall@5 +0.000, Δ nDCG@5 +0.226)

