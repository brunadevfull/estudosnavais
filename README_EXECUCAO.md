# NPPAD Phase 2B — workflow temporário independente

Fonte exclusiva do dataset: `thu-inet/NuclearPowerPlantAccidentData`
Commit obrigatório: `5aca41d76005a95a4add6b3a1ba9f9c73742c826`

O workflow:
1. clona o repositório oficial e faz checkout detached do commit fixado;
2. confirma `git rev-parse HEAD`;
3. regenera manifesto SHA-256 a partir dos bytes oficiais;
4. regenera inventário das 1.217 execuções e valida pools/exclusões;
5. roda os 19 testes de produção antes de qualquer treinamento;
6. executa Fase 2B em shards determinísticos por protocolo/domínio/seed;
7. publica somente código, manifesto, inventários, logs, configurações, predições e resultados;
8. nunca publica `NPPAD/`, `Operation_csv_data/` ou `Dose_csv_data/` como artifact.

Estratégia de tempo:
- preflight: timeout 90 min;
- group-CV: 70 shards (7 domínios × 10 seeds), timeout 300 min cada;
- LOFO: 60 shards (6 famílias × 10 seeds), timeout 300 min cada;
- extrapolação: 70 shards (7 domínios × 10 seeds), timeout 300 min cada;
- cada shard roda os 3 modelos e, quando aplicável, weighted + unweighted;
- max-parallel=8 para reduzir pressão de concorrência.

Observação de independência:
- não contém dataset enviado pela usuária;
- não contém resultados, métricas ou artefatos do Claude;
- os hashes por bloco são calculados no runner; não foram embutidos como alvos;
- apenas o SHA consolidado explicitamente congelado pelo protocolo é usado como gate.
