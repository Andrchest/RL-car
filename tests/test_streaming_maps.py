import time
import pytest
from algorithms.streaming_maps import RollingMapStore, BackgroundMapGenerator


def test_rolling_store_does_not_activate_partial_buffer_and_replaces():
    s = RollingMapStore([[f'{i}-old0', f'{i}-old1'] for i in range(5)], capacity=4, seed=8)
    for i in range(3): s.add(0, 1_000_000+i, f'new{i}')
    assert s.active(0) == ('0-old0', '0-old1')
    s.add(0, 1_000_003, 'new3')
    assert s.active(0) == ('new0', 'new1', 'new2', 'new3')
    s.add(0, 1_000_004, 'new4')
    assert len(s.active(0)) == 4 and 'new4' in s.active(0)
    assert s.active(1) == ('1-old0', '1-old1')
    with pytest.raises(ValueError): s.add(0, 42, 'bad')


def test_background_worker_generates_disjoint_unique_seeds_and_stops():
    with BackgroundMapGenerator(start_seed=1_000_000, queue_size=4, delay=0) as gen:
        records = []
        deadline = time.monotonic() + 30
        while len(records) < 6 and time.monotonic() < deadline:
            item = gen.get(timeout=.5)
            if item is not None: records.append(item)
        assert len(records) == 6
        assert [x[0] for x in records] == [0, 1, 2, 3, 4, 0]
        assert len({x[1] for x in records}) == 6
        assert all(x[1] >= 1_000_000 for x in records)
    assert not gen.process.is_alive()


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError): BackgroundMapGenerator(start_seed=999_999)
    with pytest.raises(ValueError): RollingMapStore([[]] * 5, capacity=4)
