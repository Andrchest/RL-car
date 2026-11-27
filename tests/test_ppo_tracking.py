import numpy as np
from types import SimpleNamespace
from tracking import mlflow_tracker as tracker


def test_array_example_and_candidate_without_alias(monkeypatch):
    seen = {}
    class FakeClient:
        def set_registered_model_alias(self, *args):
            raise AssertionError('candidate must not move current alias')
    monkeypatch.setattr(tracker._EquinoxPyfunc, 'log', lambda **kw: (seen.update(kw) or SimpleNamespace(model_uri='models:/x')))
    import mlflow
    monkeypatch.setattr(mlflow, 'register_model', lambda uri, name: SimpleNamespace(version='7'))
    tr = tracker.Tracker(SimpleNamespace(info=SimpleNamespace(run_id='run')), enabled=True)
    monkeypatch.setattr(tr, 'mlflow_client', lambda: FakeClient())
    example = np.zeros((2, 43), dtype=np.float32)
    result = tr.log_model_equinox(object(), forward=lambda x, y: y, example_input=example,
                                 register='robotaxi-policy', alias=None)
    assert seen['input_example'] is example
    assert result['registered']['version'] == '7'
    assert result['registered']['alias'] is None
    result = tr.log_model_equinox(object(), forward=lambda x, y: y, register='robotaxi-policy')
    assert result['registered']['alias'] is None


def test_missing_eval_telemetry_is_not_fabricated(monkeypatch):
    tr = tracker.Tracker(enabled=True)
    logged = {}
    monkeypatch.setattr(tr, 'log_metrics', lambda m, step=None: logged.update(tracker._numeric_metrics(m)))
    metrics = tr.log_eval([{'goal_reached': False, 'episode_return': 0.0}])
    assert np.isnan(metrics['eval/max_penetration_max'])
    assert np.isnan(metrics['eval/collisions_max'])
    assert 'eval/max_penetration_max' not in logged
    assert 'eval/collisions_max' not in logged
    assert logged['eval/return_std'] == 0.0
