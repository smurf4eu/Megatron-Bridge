# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Train-only JPEG re-encode augmentation in ``EuroVLTaskEncoder._cook``.

EuroVL's training images were all stored as JPEG q92 4:2:0, and its grounding collapses on
re-compressed images, worst around q75. The augmentation re-encodes a share of the training
images at random qualities. What must hold:

* off (the default) changes nothing, byte for byte;
* on, it re-encodes at a quality inside the configured range, always 4:2:0, at the same size
  (so the patch grid and the image-token count cannot move);
* the draw is reproducible from energon's worker seed and sample index (checkpoint resume)
  and varies with them (repeat visits, other workers);
* validation never sees it.
"""

import contextlib
import io
import json
import os
import random
import zlib
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from megatron.energon import WorkerConfig
from PIL import Image, JpegImagePlugin

from megatron.bridge.data.energon.euro_vl_energon_provider import EuroVLEnergonProvider
from megatron.bridge.data.energon.euro_vl_task_encoder import (
    EuroVLTaskEncoder,
    JpegAugmentConfig,
    _decode_image,
    draw_jpeg_quality,
    jpeg_reencode,
)
from megatron.bridge.models.euro_vl.moonvit.image_processing_moonvit import MoonViTImageProcessor


pytestmark = pytest.mark.unit

# The settings the Qwen3 SFT recipe trains with.
_RECIPE_CONFIG = JpegAugmentConfig(prob=0.5, quality_min=60, quality_max=100)

# --- JPEG quality read-back (from gap_analysis/grounding_debug/scripts/jpeg_quality_census.py) ---
# libjpeg's standard luminance table (ITU T.81 K.1), natural order. PIL scales it by quality, so a
# re-encode's quality can be read back from the table it wrote.
_STD_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
]  # fmt: skip
_ZIGZAG = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7,
    14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
]  # fmt: skip


def _scaled_luma(q):
    s = 5000 // q if q < 50 else 200 - 2 * q
    return [min(255, max(1, (v * s + 50) // 100)) for v in _STD_LUMA]


# Older Pillow reports tables in zig-zag order, newer in natural order: index both.
_QUALITY_BY_TABLE = {}
for _q in range(1, 101):
    _QUALITY_BY_TABLE.setdefault(tuple(_scaled_luma(_q)), _q)
    _QUALITY_BY_TABLE.setdefault(tuple(_scaled_luma(_q)[i] for i in _ZIGZAG), _q)


def _jpeg_quality(img):
    """Quality a PIL/libjpeg JPEG was written at, read from its luma table; None if not one."""
    tables = getattr(img, "quantization", None)
    if not tables:
        return None
    return _QUALITY_BY_TABLE.get(tuple(tables[0]))


# --- fixtures ----------------------------------------------------------------------------------


def _noise_image(w, h, seed=0):
    """Random pixels: any lossy re-encode changes them, so 'untouched' is checkable exactly."""
    arr = np.random.default_rng(seed).integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _stored_bytes(img):
    """How the data pipeline stores images: JPEG q92 4:2:0."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92, subsampling="4:2:0")
    return buf.getvalue()


def _crude_sample(key, n_images, size=(48, 32), multi=None):
    """A crude energon sample: ``jpg`` for one image, ``img{i}.jpg`` parts for several."""
    multi = n_images > 1 if multi is None else multi
    conversation = [
        {"role": "user", "content": "<image>" * n_images + "Where is it?"},
        {"role": "assistant", "content": "Here."},
    ]
    sample = {
        "__key__": key,
        "__restore_key__": (),
        "__subflavor__": None,
        "__subflavors__": {},
        "json": json.dumps(conversation),
    }
    for i in range(n_images):
        raw = _stored_bytes(_noise_image(*size, seed=zlib.crc32(f"{key}/{i}".encode())))
        sample[f"img{i}.jpg" if multi else "jpg"] = raw
    return sample


def _processor(in_token_limit=4096, patch_size=14):
    processor = MagicMock()
    processor.image_processor.in_token_limit = in_token_limit
    processor.image_processor.patch_size = patch_size
    return processor


def _encoder(config=None, **processor_kwargs):
    return EuroVLTaskEncoder(processor=_processor(**processor_kwargs), jpeg_augment=config)


@contextlib.contextmanager
def _energon_worker(sample_index, rank=0, world_size=1, seed_offset=0):
    """Run as energon's dataloader would: an active worker config at a given sample index."""
    worker_config = WorkerConfig(rank=rank, world_size=world_size, num_workers=1, seed_offset=seed_offset)
    worker_config.worker_activate(sample_index)
    try:
        yield
    finally:
        worker_config.worker_deactivate()


def _cook(encoder, sample, sample_index=0, **worker_kwargs):
    with _energon_worker(sample_index, **worker_kwargs):
        return encoder._cook(sample)


def _decoded(sample):
    """The images ``_cook`` produces today, without augmentation."""
    keys = sorted(k for k in sample if k.startswith("img")) or ["jpg"]
    return [_decode_image(sample[k]) for k in keys]


def _same_pixels(a, b):
    return a.size == b.size and np.array_equal(np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB")))


# --- config ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(prob=-0.1, quality_min=60, quality_max=100),
        dict(prob=1.1, quality_min=60, quality_max=100),
        dict(prob=0.5, quality_min=0, quality_max=100),
        dict(prob=0.5, quality_min=60, quality_max=101),
        dict(prob=0.5, quality_min=90, quality_max=80),
    ],
)
def test_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        JpegAugmentConfig(**kwargs)


def test_config_has_no_defaults():
    """Every run states its augmentation explicitly (repo rule: no hidden config defaults)."""
    with pytest.raises(TypeError):
        JpegAugmentConfig()


# --- 1. disabled means identical ----------------------------------------------------------------


@pytest.mark.parametrize("n_images", [1, 3])
def test_disabled_is_pixel_identical(n_images):
    """The default (no config) takes today's path exactly, with or without a worker context."""
    sample = _crude_sample("off", n_images)
    expected = _decoded(sample)
    for cooked in (_encoder()._cook(sample), _cook(_encoder(), sample, sample_index=7)):
        assert len(cooked.imgs) == n_images
        for got, want in zip(cooked.imgs, expected):
            assert _same_pixels(got, want)


# --- 2. prob=1 re-encodes every image, in range, 4:2:0, same size --------------------------------


@pytest.mark.parametrize("n_images", [1, 4])
def test_prob_one_reencodes_every_image(n_images):
    sample = _crude_sample("all", n_images)
    expected = _decoded(sample)
    cooked = _cook(_encoder(JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100)), sample)
    for got, want in zip(cooked.imgs, expected):
        assert not _same_pixels(got, want)
        assert got.size == want.size
        assert got.mode == "RGB"
        assert 60 <= _jpeg_quality(got) <= 100
        assert JpegImagePlugin.get_sampling(got) == 2  # 4:2:0


@pytest.mark.parametrize("quality", [60, 75, 100])
def test_reencode_writes_exactly_the_drawn_quality(quality):
    """A one-value range pins the draw, so the written table must be exactly that quality."""
    sample = _crude_sample(f"q{quality}", 1)
    cooked = _cook(_encoder(JpegAugmentConfig(prob=1.0, quality_min=quality, quality_max=quality)), sample)
    assert _jpeg_quality(cooked.imgs[0]) == quality


def test_reencode_converts_non_rgb_modes():
    """Palette / alpha images cannot be saved as JPEG directly; the helper converts first."""
    for mode in ("P", "RGBA", "LA", "L"):
        img = _noise_image(40, 30).convert(mode)
        out = jpeg_reencode(img, quality=80)
        assert out.mode == "RGB" and out.size == img.size


# --- 3. prob=0 changes nothing ------------------------------------------------------------------


def test_prob_zero_changes_nothing():
    sample = _crude_sample("never", 3)
    expected = _decoded(sample)
    cooked = _cook(_encoder(JpegAugmentConfig(prob=0.0, quality_min=60, quality_max=100)), sample)
    for got, want in zip(cooked.imgs, expected):
        assert _same_pixels(got, want)


# --- 4. rate and spread -------------------------------------------------------------------------


def test_draw_rate_and_spread():
    draws = [draw_jpeg_quality(random.Random(i), _RECIPE_CONFIG) for i in range(4000)]
    qualities = [q for q in draws if q is not None]
    assert abs(len(qualities) / len(draws) - 0.5) < 0.05
    assert min(qualities) == 60 and max(qualities) == 100
    assert len(set(qualities)) == 41  # every value in 60..100 drawn
    assert abs(np.mean(qualities) - 80) < 2


def test_rate_through_the_encoder():
    """The same rate holds end to end, with the seed coming from energon's sample index."""
    encoder = _encoder(_RECIPE_CONFIG)
    sample = _crude_sample("rate", 1, size=(16, 16))
    expected = _decoded(sample)[0]
    changed = [not _same_pixels(_cook(encoder, sample, sample_index=i).imgs[0], expected) for i in range(600)]
    assert abs(np.mean(changed) - 0.5) < 0.07


# --- 5. determinism and variation ---------------------------------------------------------------


def test_same_worker_and_index_reproduce_the_draw():
    """What a checkpoint resume relies on: energon restores the sample index, and a fresh encoder
    (another process) at the same worker and index produces the same images."""
    sample = _crude_sample("resume", 3)
    config = JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100)
    first = _cook(_encoder(config), sample, sample_index=1234, rank=1, world_size=4)
    again = _cook(_encoder(config), sample, sample_index=1234, rank=1, world_size=4)
    for a, b in zip(first.imgs, again.imgs):
        assert _jpeg_quality(a) == _jpeg_quality(b)
        assert _same_pixels(a, b)


def test_draw_varies_with_index_key_and_worker():
    config = JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100)
    encoder = _encoder(config)
    sample = _crude_sample("vary", 1)

    by_index = {_jpeg_quality(_cook(encoder, sample, sample_index=i).imgs[0]) for i in range(30)}
    assert len(by_index) >= 10  # a repeated sample gets a fresh draw on each visit

    by_key = {_jpeg_quality(_cook(encoder, _crude_sample(f"key{k}", 1), sample_index=5).imgs[0]) for k in range(30)}
    assert len(by_key) >= 10  # two datasets at the same index in one worker do not draw alike

    by_rank = {_jpeg_quality(_cook(encoder, sample, sample_index=5, rank=r, world_size=30).imgs[0]) for r in range(30)}
    assert len(by_rank) >= 10


def test_augmentation_leaves_global_rngs_untouched():
    """Each image draws from a private generator, so other randomness in the worker is unaffected."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    expected = (random.random(), np.random.rand(), torch.rand(1).item())
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    _cook(_encoder(JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100)), _crude_sample("rng", 3))
    assert (random.random(), np.random.rand(), torch.rand(1).item()) == expected


# --- 6. multi-image samples draw per image ------------------------------------------------------


def test_multi_image_draws_are_independent():
    cooked = _cook(_encoder(JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100)), _crude_sample("multi", 8))
    assert len({_jpeg_quality(img) for img in cooked.imgs}) > 1


# --- 7. visual-token count unchanged ------------------------------------------------------------


@pytest.mark.parametrize("size", [(640, 480), (300, 200), (1024, 647), (2400, 1350), (90, 600)])
def test_patch_grid_unchanged(size):
    """Same size in, same size out: the MoonViT grid (hence the image-token count that
    masked_scatter aligns against) cannot move. Uses the processor the Qwen3 recipe ships."""
    proc = MoonViTImageProcessor(
        patch_size=14, pad_input=True, in_token_limit=4096, merge_kernel_size=[2, 2], min_token_limit=336
    )
    img = _noise_image(*size)
    _, grid = proc._preprocess(img)
    for quality in (60, 80, 100):
        _, grid_aug = proc._preprocess(jpeg_reencode(img, quality=quality))
        assert grid_aug == grid


# --- 8. validation never augments ---------------------------------------------------------------


def _euro_vl_provider(**kwargs):
    return EuroVLEnergonProvider(
        root="/nonexistent",
        mixture_file="/nonexistent/mixture.yaml",
        seq_length=64,
        micro_batch_size=1,
        global_batch_size=8,
        num_workers=1,
        **kwargs,
    )


def test_provider_refuses_augmented_validation():
    augmented = _encoder(_RECIPE_CONFIG)
    # No separate validation encoder: validation would reuse the augmented training one.
    with pytest.raises(ValueError, match="validation"):
        _euro_vl_provider(task_encoder=augmented).build_datasets(MagicMock())
    # A validation encoder that itself augments.
    with pytest.raises(ValueError, match="validation"):
        _euro_vl_provider(task_encoder=_encoder(), validation_task_encoder=augmented).build_datasets(MagicMock())


def test_provider_accepts_clean_validation():
    """Past the guard, the provider goes on to discover datasets -- stubbed here to stop."""
    with patch.object(EuroVLEnergonProvider, "_discover_datasets", side_effect=RuntimeError("past the guard")):
        for kwargs in (
            dict(task_encoder=_encoder(_RECIPE_CONFIG), validation_task_encoder=_encoder()),
            dict(task_encoder=_encoder()),  # no augmentation anywhere: today's setup
        ):
            with pytest.raises(RuntimeError, match="past the guard"):
                _euro_vl_provider(**kwargs).build_datasets(MagicMock())


def test_validation_encoder_cooks_stored_images():
    """The encoder validation gets cooks the images exactly as stored, in a worker too."""
    sample = _crude_sample("val", 2)
    cooked = _cook(_encoder(), sample, sample_index=3)
    for got, want in zip(cooked.imgs, _decoded(sample)):
        assert _same_pixels(got, want)


# --- guards -------------------------------------------------------------------------------------


def test_large_images_are_left_alone():
    """Above 16x the processor's target area the re-encode is skipped (CPU and host memory).
    in_token_limit=16 puts the cap at 16 * 16 * 14**2 = 50,176 px."""
    encoder = _encoder(JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100), in_token_limit=16)
    small, large = _crude_sample("small", 1, size=(200, 200)), _crude_sample("large", 1, size=(300, 200))
    assert not _same_pixels(_cook(encoder, small).imgs[0], _decoded(small)[0])
    assert _same_pixels(_cook(encoder, large).imgs[0], _decoded(large)[0])


def test_requires_an_energon_worker():
    """No silent fallback: outside a dataloader worker there is no restorable seed."""
    with pytest.raises(RuntimeError, match="worker"):
        _encoder(_RECIPE_CONFIG)._cook(_crude_sample("no_worker", 1))


def test_text_only_sample_needs_no_worker():
    sample = _crude_sample("text", 0)
    assert _encoder(_RECIPE_CONFIG)._cook(sample).imgs is None


def test_non_pil_image_is_rejected():
    """Only decoded PIL images are augmented; a tensor (energon auto_decode=True) is an error,
    not a silent skip. The EuroVL recipes all set auto_decode=False."""
    sample = _crude_sample("tensor", 1)
    sample["jpg"] = torch.zeros(3, 8, 8, dtype=torch.uint8)
    with pytest.raises(TypeError, match="PIL"):
        _cook(_encoder(_RECIPE_CONFIG), sample)


def test_video_frames_are_not_augmented():
    frames = [_noise_image(32, 32, seed=i) for i in range(3)]
    encoder = _encoder(JpegAugmentConfig(prob=1.0, quality_min=60, quality_max=100))
    encoder.processor.video_processor.decode_video_bytes.return_value = (frames, [0.0, 1.0, 2.0])
    sample = _crude_sample("video", 0)
    sample["json"] = sample["json"].replace("Where", "<video>Where")
    sample["mp4"] = b"not decoded here"
    cooked = _cook(encoder, sample)
    assert all(got is want for got, want in zip(cooked.videos[0], frames))


# --- recipe -------------------------------------------------------------------------------------


_SFT_RECIPES = {
    # recipe name -> (assembled HF dir attribute, PA checkpoint path relative to EUROVL_RUNS)
    "euro_vl_2b_sft_config": ("EUROVL_HF", "eurollm_pa_v2_v128512/iter_0003720/"),
    "qwen3_euro_vl_2b_sft_config": ("QWEN3_EUROVL_HF", "qwen3_pa_pyav_vect/iter_0003720/"),
}
_ENCODER_ATTRS = (
    "seq_length",
    "sqrt_loss_weighting",
    "min_answer_tokens_after_trim",
    "supervise_turn_end",
    "pixel_dtype",
)


def _sft_recipe(name):
    from megatron.bridge.recipes.euro_vl import euro_vl as recipes

    hf_attr, pa = _SFT_RECIPES[name]
    if not all(os.path.isdir(p) for p in (getattr(recipes, hf_attr), f"{recipes.EUROVL_RUNS}/{pa}")):
        pytest.skip(f"{name} needs its processor and PA checkpoint (cluster only)")
    return getattr(recipes, name)()


@pytest.mark.parametrize("name", sorted(_SFT_RECIPES))
def test_sft_recipe_augments_training_only(name, monkeypatch):
    monkeypatch.delenv("EUROVL_JPEG_AUG_PROB", raising=False)
    cfg = _sft_recipe(name)
    train, val = cfg.dataset.task_encoder, cfg.dataset.validation_task_encoder
    assert train.jpeg_augment == _RECIPE_CONFIG
    assert val is not None and val.jpeg_augment is None
    assert val.processor is train.processor
    assert train.pixel_dtype == cfg.model.params_dtype == torch.bfloat16
    for attr in _ENCODER_ATTRS:
        assert getattr(val, attr) == getattr(train, attr), attr


_IMAGE_PROCESSOR_ATTRS = ("min_token_limit", "in_token_limit", "patch_size", "merge_kernel_size", "pad_input")


def test_sft_recipes_share_encoder_settings(monkeypatch):
    """Both backbones' full SFT feed the same data treatment; only the tokenizer differs.

    Includes the image processor: the Qwen3 assembled HF dir carried a hand-added
    min_token_limit that the EuroLLM dir lacked, and comparing encoder fields alone missed it.
    """
    monkeypatch.delenv("EUROVL_JPEG_AUG_PROB", raising=False)
    eurollm, qwen3 = (_sft_recipe(n) for n in sorted(_SFT_RECIPES))
    for which in ("task_encoder", "validation_task_encoder"):
        a, b = getattr(eurollm.dataset, which), getattr(qwen3.dataset, which)
        for attr in _ENCODER_ATTRS + ("jpeg_augment",):
            assert getattr(a, attr) == getattr(b, attr), f"{which}.{attr}"
        ia, ib = a.processor.image_processor, b.processor.image_processor
        for attr in _IMAGE_PROCESSOR_ATTRS:
            assert getattr(ia, attr) == getattr(ib, attr), f"{which}.image_processor.{attr}"


@pytest.mark.parametrize("name", sorted(_SFT_RECIPES))
def test_sft_recipe_image_token_floor(name):
    """Small images are upscaled to the 336-patch floor in training, whatever the HF dir says."""
    from megatron.bridge.models.euro_vl.utils import compute_moonvit_visual_tokens
    from megatron.bridge.recipes.euro_vl.euro_vl import SFT_IMAGE_MIN_TOKEN_LIMIT

    image_processor = _sft_recipe(name).dataset.task_encoder.processor.image_processor
    assert image_processor.min_token_limit == SFT_IMAGE_MIN_TOKEN_LIMIT == 336
    assert compute_moonvit_visual_tokens((224, 224), image_processor) == 100  # 64 without the floor
    assert compute_moonvit_visual_tokens((640, 480), image_processor) == 414  # above the floor: unchanged


@pytest.mark.parametrize("name", sorted(_SFT_RECIPES))
def test_sft_recipe_jpeg_switch_off(name, monkeypatch):
    monkeypatch.setenv("EUROVL_JPEG_AUG_PROB", "0")
    assert _sft_recipe(name).dataset.task_encoder.jpeg_augment is None
