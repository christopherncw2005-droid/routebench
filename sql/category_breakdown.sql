-- Quality, failures and cost for every strategy x prompt category (test split).
SELECT
    s.strategy,
    p.category,
    COUNT(*)                                                AS n,
    AVG(s.correct)                                          AS quality,
    AVG(s.outcome IN ('invalid_format', 'provider_error'))  AS failure_rate,
    AVG(s.cost_usd) * 1000                                  AS cost_per_1k_requests,
    AVG(s.route <> 'large')                                 AS share_handled_by_small
FROM strategy_results AS s
JOIN prompts AS p ON p.id = s.prompt_id
WHERE s.run_id = :run_id
GROUP BY s.strategy, p.category
ORDER BY p.category, s.strategy;
