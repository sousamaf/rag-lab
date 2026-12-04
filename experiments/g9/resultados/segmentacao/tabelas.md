### Comparação principal (baseline x implementação)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 48.4 | 28885 | 0.9 | 0.0 |

### Variação do raio (com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 48.4 | 28885 | 0.9 | 0.0 |

### Segmentação (raio 1, com mesclagem)

| Configuração | Raio | recall@k original (evidências finais) | recall@k da busca (apoio) | Cobertura ponderada (modificada) | Contexto (caracteres) | Sentenças repetidas | Tempo do módulo (ms) | Tempo do LLM (ms) | Citações distintas | Citações a fonte inexistente |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| g9-mesclagem | 1 | 0.405 | 0.548 | 0.914 | 911 | 0.0 | 48.4 | 28885 | 0.9 | 0.0 |
| g9-segmentacao | 1 | 0.405 | 0.548 | 0.914 | 917 | 0.0 | 38.7 | 31796 | 0.9 | 0.0 |
| g9-paragrafo | 1 | 0.405 | 0.548 | 0.886 | 769 | 0.0 | 54.2 | 35630 | 1.8 | 0.0 |
