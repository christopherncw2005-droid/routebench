-- How often the small model is enough: compare the two tiers on the same prompts.
-- "small_ok_large_ok" prompts are pure savings when routed small; "small_fail_large_ok"
-- prompts are the ones a router must send to the large model.
SELECT
    p.category,
    p.difficulty,
    COUNT(*)                                                         AS n,
    AVG(sm.outcome = 'correct')                                      AS small_quality,
    AVG(lg.outcome = 'correct')                                      AS large_quality,
    AVG(sm.outcome = 'correct' AND lg.outcome = 'correct')           AS small_ok_large_ok,
    AVG(sm.outcome <> 'correct' AND lg.outcome = 'correct')          AS small_fail_large_ok,
    AVG(sm.outcome = 'correct' AND lg.outcome <> 'correct')          AS small_ok_large_fail,
    AVG(sm.outcome <> 'correct' AND lg.outcome <> 'correct')         AS both_fail
FROM prompts AS p
JOIN responses AS sm ON sm.prompt_id = p.id AND sm.tier = 'small' AND sm.run_id = :run_id
JOIN responses AS lg ON lg.prompt_id = p.id AND lg.tier = 'large' AND lg.run_id = :run_id
GROUP BY p.category, p.difficulty
ORDER BY p.category, CASE p.difficulty WHEN 'easy' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END;
