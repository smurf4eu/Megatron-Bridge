"""EuroVLEnergonProvider repeat-factor cap: 4 by default, raisable only through max_repeat_factor."""

from types import SimpleNamespace

import pytest

from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider


def _resolve(tmp_path, mixture: str, **cap):
    (tmp_path / "text" / "chat" / "big" / ".nv-meta").mkdir(parents=True)
    (tmp_path / "text" / "chat" / "small" / ".nv-meta").mkdir(parents=True)
    (tmp_path / "mixture.yaml").write_text(mixture)
    provider = SimpleNamespace(
        root=str(tmp_path),
        mixture_file=str(tmp_path / "mixture.yaml"),
        max_repeat_factor=cap.get("max_repeat_factor", EuroVLEnergonProvider.max_repeat_factor),
        _flatten_mixture_yaml=EuroVLEnergonProvider._flatten_mixture_yaml,
    )
    datasets = EuroVLEnergonProvider._discover_datasets(provider)
    return {
        k.rsplit("/", 1)[-1]: r for k, r in EuroVLEnergonProvider._resolve_repeat_factors(provider, datasets).items()
    }


@pytest.mark.unit
def test_default_cap_rejects_factors_above_four(tmp_path):
    assert EuroVLEnergonProvider.max_repeat_factor == 4.0
    with pytest.raises(ValueError, match=r"must be in \[0, 4.0\]"):
        _resolve(tmp_path, "text:\n  chat:\n    small: 21.3\n")


@pytest.mark.unit
def test_raised_cap_accepts_a_partial_regeneration_at_full_weight(tmp_path):
    factors = _resolve(tmp_path, "text:\n  chat:\n    big: 0\n    small: 21.3\n", max_repeat_factor=25.0)
    assert factors == {"big": 0.0, "small": 21.3}


@pytest.mark.unit
def test_raised_cap_still_rejects_negative_factors(tmp_path):
    with pytest.raises(ValueError, match="must be in"):
        _resolve(tmp_path, "text:\n  chat:\n    small: -1\n", max_repeat_factor=25.0)
