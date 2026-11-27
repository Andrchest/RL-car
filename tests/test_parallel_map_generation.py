import pytest
from algorithms.parallel_map_generation import generate_maps
from env.maps.serialization import dumps


def test_parallel_matches_serial_and_preserves_order():
    requests = [(4, 11), (0, 5), (2, 7), (1, 1), (3, 3)]
    sequential = [dumps(spec) for spec in generate_maps(requests, workers=1, chunk_size=2)]
    parallel = [dumps(spec) for spec in generate_maps(iter(requests), workers=2, chunk_size=2, max_inflight=2)]
    assert parallel == sequential


def test_invalid_limits():
    with pytest.raises(ValueError): list(generate_maps([], workers=0))
    with pytest.raises(ValueError): list(generate_maps([], workers=1, max_inflight=0))
