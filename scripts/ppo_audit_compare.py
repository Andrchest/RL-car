"""Compare behavior-audit episode outcomes against a prior evaluation artifact."""
import json
import mlflow
import tracking.mlflow_tracker  # configure existing server

a = mlflow.artifacts.load_dict('runs:/8912851fa4864775b7c4f3109f08337c/behavior/episodes.json')['rows']
b = mlflow.artifacts.load_dict('runs:/7bd885503a8a439aabd5866365a36d19/evaluation/test-ppo.json')['rows']
for level in range(3):
    for row, original in zip([r for r in a if r['level'] == level], b[str(level)]):
        if row['success'] != bool(original['goal_reached']) or abs(row['episode_return'] - original['episode_return']) > .01:
            print('difference', level, row['seed'], 'audit', row['success'], row['episode_return'], row['environment_collision_count'],
                  'prior', bool(original['goal_reached']), original['episode_return'], original['collisions'])
l2 = [r for r in a if r['level'] == 2]
for label, pred in [('success_no_contact', lambda r: r['success'] and r['contact_step_count'] == 0),
                    ('success_contact', lambda r: r['success'] and r['contact_step_count'] > 0),
                    ('failure', lambda r: not r['success']),
                    ('reverse', lambda r: r['reverse_time_fraction'] > 0),
                    ('impact', lambda r: r['impact_event_estimate'] > 0)]:
    print(label, sum(pred(r) for r in l2))
print('top impacts', json.dumps(sorted(l2, key=lambda r: r['impact_event_peak_max'] or 0, reverse=True)[:3]))
