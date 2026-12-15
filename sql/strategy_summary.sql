-- Headline metrics per routing strategy on the held-out test split.
-- Percentile latencies are added in Python (SQLite has no percentile function).
SELECT
    s.strategy,
    COUNT(*)                                                        AS n,
    AVG(s.correct)                                                  AS quality,
    AVG(s.outcome = 'wrong_answer')                                 AS wrong_answer_rate,
    AVG(s.outcome = 'invalid_format')                               AS invalid_format_rate,
    AVG(s.outcome = 'provider_error')                               AS provider_error_rate,
    AVG(s.outcome IN ('invalid_format', 'provider_error'))          AS failure_rate,
    AVG(s.cost_usd) * 1000                                          AS cost_per_1k_requests,
    SUM(s.cost_usd) / NULLIF(SUM(s.correct), 0) * 1000              AS cost_per_1k_correct,
    AVG(s.input_tokens)                                             AS avg_input_tokens,
    AVG(s.output_tokens)                                            AS avg_output_tokens,
    AVG(s.latency_ms)                                               AS mean_latency_ms,
    AVG(s.route = 'small')                                          AS share_small_only,
    AVG(s.route = 'small>large')                                    AS escalation_rate
FROM strategy_results AS s
WHERE s.run_id = :run_id
GROUP BY s.strategy
ORDER BY cost_per_1k_requests;
