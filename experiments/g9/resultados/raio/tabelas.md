### Comparação principal (baseline x implementação)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 47.5 | 30277 | 1.3 | 0.0 |

### Variação do raio (com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-raio0 | 0 | 0.548 | 0.548 | 0.571 | 508 | 0.0 | 62.6 | 36690 | 2.0 | 0.0 |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 47.5 | 30277 | 1.3 | 0.0 |
| g9-raio2 | 2 | 0.405 | 0.548 | 1.000 | 1214 | 0.0 | 40.4 | 32825 | 0.9 | 0.0 |
| g9-raio3 | 3 | 0.405 | 0.548 | 1.000 | 1353 | 0.0 | 33.3 | 33714 | 1.1 | 0.0 |

### Segmentação (raio 1, com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 47.5 | 30277 | 1.3 | 0.0 |
