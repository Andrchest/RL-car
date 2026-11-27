import jax
from algorithms.ppo import ActorCritic
from algorithms.provenance import runtime_manifest, source_manifest


def test_manifest_records_sources_without_env_files(tmp_path):
    src = tmp_path / 'src/algorithms'
    src.mkdir(parents=True)
    (src / 'module.py').write_text('value = 1\n')
    (src / '.env').write_text('secret')
    manifest = source_manifest(tmp_path)
    assert list(manifest) == ['src/algorithms/module.py']
    assert len(manifest['src/algorithms/module.py']) == 64
    result = runtime_manifest(tmp_path, ActorCritic(jax.random.PRNGKey(0), hidden_width=128))
    assert result['trainable_parameter_count'] > 0
    assert result['source_sha256'] == manifest
