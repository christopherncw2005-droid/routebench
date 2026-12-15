-- Where each strategy loses quality: outcome counts by category and difficulty.
SELECT
    s.strategy,
    p.category,
    p.difficulty,
    s.outcome,
    COUNT(*) AS n
FROM strategy_results AS s
JOIN prompts AS p ON p.id = s.prompt_id
WHERE s.run_id = :run_id
  AND s.outcome <> 'correct'
GROUP BY s.strategy, p.category, p.difficulty, s.outcome
ORDER BY s.strategy, n DESC;
