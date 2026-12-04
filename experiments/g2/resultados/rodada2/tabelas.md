# G2 · Resultados (20261204T083726Z-07ba1235)

Commit `99bc9867c1477b882377f4f8fe2ad096f8f89e13` · LLM `llama3.2:3b` · embeddings `embeddinggemma:300m` · 24 perguntas · 135 trechos · candidate_k=12 · 3 repetições

B0 = só a pergunta · H1 = pergunta + documento hipotético (HyDE no pipeline) · HDOC = diagnóstico, só o documento hipotético

## T1 · Tabela principal (k = 5)

| Configuração | recall@5 (original) | nDCG@5 graduado (modificada) | MRR | hit@1 |
|---|---|---|---|---|
| B0 | 0.954 | 0.867 | 0.889 | 0.778 |
| H1 | 1.000 | 0.907 | 0.917 | 0.852 |
| HDOC | 0.954 | 0.903 | 0.954 | 0.926 |
| Δ H1−B0 | +0.046 | +0.040 | +0.028 | +0.074 |
| Δ HDOC−B0 | +0.000 | +0.036 | +0.065 | +0.148 |

## T2 · recall@k e nDCG@k por corte

| k | B0 recall | H1 recall | HDOC recall | B0 nDCG | H1 nDCG | HDOC nDCG |
|---|---|---|---|---|---|---|
| 1 | 0.435 | 0.491 | 0.537 | 0.750 | 0.824 | 0.898 |
| 3 | 0.889 | 0.873 | 0.861 | 0.831 | 0.843 | 0.856 |
| 5 | 0.954 | 1.000 | 0.954 | 0.867 | 0.907 | 0.903 |
| 10 | 1.000 | 1.000 | 0.981 | 0.890 | 0.907 | 0.913 |

## T3 · Por perfil (recall@5 · nDCG@5)

| Perfil | B0 r@5 | H1 r@5 | HDOC r@5 | B0 nDCG@5 | H1 nDCG@5 | HDOC nDCG@5 |
|---|---|---|---|---|---|---|
| literal | 1.000 | 1.000 | 0.917 | 0.928 | 0.917 | 0.915 |
| semantica | 0.944 | 1.000 | 1.000 | 0.799 | 0.832 | 0.853 |
| composta | 0.917 | 1.000 | 0.944 | 0.873 | 0.971 | 0.940 |

## T4 · Score do 1º resultado (com × sem resposta na base)

| Configuração | com resposta | sem resposta | diferença |
|---|---|---|---|
| B0 | 0.604 | 0.428 | +0.177 |
| H1 | 0.630 | 0.428 | +0.203 |
| HDOC | 0.623 | 0.407 | +0.216 |

## T5 · Custo da preparação da consulta (mediana por consulta)

| Configuração | HyDE (ms) | Embedding (ms) | fração do top-5 vinda do doc. hipotético |
|---|---|---|---|
| B0 | 0.0 | 60.2 | — |
| H1 | 3225.9 | 106.6 | 0.53 |
| HDOC | — | — | — |

## T6 · Variabilidade entre repetições (recall@5 · nDCG@5 · MRR)

| Configuração | Repetição | recall@5 | nDCG@5 | MRR |
|---|---|---|---|---|
| B0 | 1 | 0.954 | 0.867 | 0.889 |
| B0 | 2 | 0.954 | 0.867 | 0.889 |
| B0 | 3 | 0.954 | 0.867 | 0.889 |
| H1 | 1 | 1.000 | 0.895 | 0.907 |
| H1 | 2 | 1.000 | 0.918 | 0.935 |
| H1 | 3 | 1.000 | 0.907 | 0.907 |
| HDOC | 1 | 0.944 | 0.901 | 0.963 |
| HDOC | 2 | 0.944 | 0.901 | 0.963 |
| HDOC | 3 | 0.972 | 0.907 | 0.935 |

## T7 · Por pergunta (média das repetições)

| Pergunta | Perfil | B0 r@5 | B0 nDCG@5 | B0 1ª pos. | H1 r@5 | H1 nDCG@5 | H1 1ª pos. | HDOC r@5 | HDOC nDCG@5 | HDOC 1ª pos. |
|---|---|---|---|---|---|---|---|---|---|---|
| L01 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L02 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L03 | literal | 1.00 | 0.88 | 1 | 1.00 | 0.85 | 1 | 0.50 | 0.61 | 1 |
| L04 | literal | 1.00 | 0.69 | 2 | 1.00 | 0.65 | 2 | 1.00 | 0.88 | 1 |
| L05 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| L06 | literal | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| S01 | semantica | 0.67 | 0.53 | 1 | 1.00 | 0.81 | 1 | 1.00 | 0.81 | 1 |
| S02 | semantica | 1.00 | 0.63 | 2 | 1.00 | 0.88 | 2 | 1.00 | 1.00 | 1 |
| S03 | semantica | 1.00 | 0.63 | 2 | 1.00 | 0.50 | 3 | 1.00 | 0.50 | 3 |
| S04 | semantica | 1.00 | 1.00 | 1 | 1.00 | 0.93 | 1 | 1.00 | 0.93 | 1 |
| S05 | semantica | 1.00 | 1.00 | 1 | 1.00 | 0.88 | 1 | 1.00 | 0.88 | 1 |
| S06 | semantica | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C01 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C02 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C03 | composta | 1.00 | 0.85 | 1 | 1.00 | 0.98 | 1 | 1.00 | 1.00 | 1 |
| C04 | composta | 0.50 | 0.39 | 2 | 1.00 | 0.84 | 1 | 0.67 | 0.64 | 1 |
| C05 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |
| C06 | composta | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 | 1.00 | 1.00 | 1 |

## T8 · Perguntas em que a métrica modificada muda a leitura

**H1 × B0:** L03 (Δ recall@5 +0.000, Δ nDCG@5 -0.027), L04 (Δ recall@5 +0.000, Δ nDCG@5 -0.043), S02 (Δ recall@5 +0.000, Δ nDCG@5 +0.246), S03 (Δ recall@5 +0.000, Δ nDCG@5 -0.131), S04 (Δ recall@5 +0.000, Δ nDCG@5 -0.067), S05 (Δ recall@5 +0.000, Δ nDCG@5 -0.123), C03 (Δ recall@5 +0.000, Δ nDCG@5 +0.129)

**HDOC × B0:** L04 (Δ recall@5 +0.000, Δ nDCG@5 +0.184), S02 (Δ recall@5 +0.000, Δ nDCG@5 +0.369), S03 (Δ recall@5 +0.000, Δ nDCG@5 -0.131), S04 (Δ recall@5 +0.000, Δ nDCG@5 -0.067), S05 (Δ recall@5 +0.000, Δ nDCG@5 -0.123), C03 (Δ recall@5 +0.000, Δ nDCG@5 +0.147)

