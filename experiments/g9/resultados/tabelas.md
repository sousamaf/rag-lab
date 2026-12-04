### Comparação principal (baseline x implementação)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-desligado | 1 | 0.548 | 0.548 | 0.571 | 508 | 0.0 | 0.0 | 2970 | 1.6 | 0.0 |
| g9-referencia | 1 | 0.548 | 0.548 | 0.914 | 1124 | 2.4 | 117.3 | 2784 | 1.2 | 0.0 |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 34.5 | 2362 | 1.3 | 0.0 |
| g9-mesclagem-reposicao | 1 | 0.405 | 0.548 | 0.914 | 1214 | 0.0 | 50.1 | 1938 | 0.6 | 0.0 |

### Variação do raio (com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 34.5 | 2362 | 1.3 | 0.0 |

### Segmentação (raio 1, com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 34.5 | 2362 | 1.3 | 0.0 |
