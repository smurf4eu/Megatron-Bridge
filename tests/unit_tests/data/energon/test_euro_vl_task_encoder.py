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

import json
import unittest
from unittest.mock import MagicMock

import torch
from megatron.energon import SkipSample
from PIL import Image

from megatron.bridge.data.energon.euro_vl_task_encoder import EuroVLTaskEncoder
from megatron.bridge.data.energon.task_encoder_utils import ChatMLSample


# Marker ids the mock renders, matching the real chat template's
# "<|im_start|>{role}\n{content}<|im_end|>". The loss mask is derived from these (see
# euro_vl_task_encoder.assistant_answer_spans), so a mock's input_ids must look like a real
# rendering: an assistant header followed by the answer.
_MOCK_IM_START, _MOCK_ASSISTANT, _MOCK_NEWLINE, _MOCK_IM_END = 3, 10, 271, 4
_ASSISTANT_HEADER = [_MOCK_IM_START, _MOCK_ASSISTANT, _MOCK_NEWLINE]


def _with_answer(prefix_ids, answer_ids=(12,), close=True):
    """``prefix_ids`` then a rendered assistant turn, as the real template would emit it."""
    tail = [*_ASSISTANT_HEADER, *answer_ids] + ([_MOCK_IM_END] if close else [])
    return torch.tensor([list(prefix_ids) + tail])


def _make_processor(input_ids=None, encode_return=None, apply_chat_template_return="Hi there"):
    """Build a mock EuroVLProcessor sufficient to drive encode_sample."""
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    tokenizer.eos_token_id = _MOCK_IM_END
    tokenizer.unk_token_id = 0
    # Only these three are reached by the marker-based loss mask.
    tokenizer.convert_tokens_to_ids.side_effect = lambda t: {
        "<|im_start|>": _MOCK_IM_START,
        "<|im_end|>": _MOCK_IM_END,
    }.get(t, 0)
    tokenizer.side_effect = lambda text, add_special_tokens=False: {"input_ids": list(_ASSISTANT_HEADER)}
    tokenizer.added_tokens_decoder = {}

    processor = MagicMock()
    processor.tokenizer = tokenizer
    processor.apply_chat_template.return_value = apply_chat_template_return
    processor.image_token_id = 99
    processor.video_token_id = 98

    if input_ids is None:
        input_ids = _with_answer([], close=False)
    if encode_return is None:
        encode_return = [12, 13]
    tokenizer.encode.return_value = encode_return

    processor.return_value = {"input_ids": input_ids}
    return processor


class TestEuroVLTaskEncoderCook(unittest.TestCase):
    """``_cook`` must accept text-only crude samples (e.g. ``text/*/euroblocks``), which
    carry no ``jpg``/``img{i}``/``mp4`` part at all -- only a ``json`` conversation.
    """

    def _encoder(self):
        return EuroVLTaskEncoder(processor=_make_processor())

    def test_text_only_sample_does_not_raise(self):
        conversation = json.dumps(
            [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ]
        )
        crude_sample = {
            "__key__": "text_sample_1",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": conversation,
        }
        cooked = self._encoder()._cook(crude_sample)
        self.assertIsNone(cooked.imgs)
        self.assertIsNone(cooked.videos)
        self.assertEqual(cooked.conversation, conversation)

    def test_text_only_sample_with_bytes_conversation(self):
        conversation = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
        crude_sample = {
            "__key__": "text_sample_2",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": json.dumps(conversation).encode("utf-8"),
        }
        cooked = self._encoder()._cook(crude_sample)
        self.assertIsNone(cooked.imgs)
        self.assertIsNone(cooked.videos)
        self.assertEqual(json.loads(cooked.conversation), conversation)

    def test_sample_with_no_conversation_still_raises(self):
        """A sample missing the conversation entirely is still a real error (unrelated to
        the text-only fix), not a silently-accepted empty sample."""
        crude_sample = {"__key__": "broken_sample"}
        with self.assertRaises(KeyError):
            self._encoder()._cook(crude_sample)

    def test_text_only_sample_encodes_end_to_end(self):
        """A text-only crude sample should cook and encode without touching any vision path."""
        conversation = json.dumps(
            [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ]
        )
        crude_sample = {
            "__key__": "text_sample_3",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": conversation,
        }
        encoder = self._encoder()
        cooked = encoder._cook(crude_sample)
        encoded = encoder.encode_sample(cooked)
        self.assertEqual(encoded.visual_tensors, {})
        self.assertEqual(tuple(encoded.input_ids.shape), (4,))


class TestEuroVLTaskEncoderMaxNumImages(unittest.TestCase):
    """``_cook`` must reject samples with more images than ``max_num_images`` before
    decoding any of them (cheap pre-filter; see ``EuroVLTaskEncoder.__init__``)."""

    def test_too_many_images_raises_skip_sample(self):
        conversation = json.dumps(
            [{"role": "user", "content": "<image>" * 17}, {"role": "assistant", "content": "ok"}]
        )
        crude_sample = {
            "__key__": "too_many_images",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": conversation,
        }
        for i in range(17):
            crude_sample[f"img{i}.jpg"] = Image.new("RGB", (4, 4))

        encoder = EuroVLTaskEncoder(processor=_make_processor(), max_num_images=16)
        with self.assertRaises(SkipSample):
            encoder._cook(crude_sample)

    def test_within_max_num_images_does_not_raise(self):
        conversation = json.dumps(
            [{"role": "user", "content": "<image>" * 16}, {"role": "assistant", "content": "ok"}]
        )
        crude_sample = {
            "__key__": "exactly_max_images",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": conversation,
        }
        for i in range(16):
            crude_sample[f"img{i}.jpg"] = Image.new("RGB", (4, 4))

        encoder = EuroVLTaskEncoder(processor=_make_processor(), max_num_images=16)
        cooked = encoder._cook(crude_sample)
        self.assertEqual(len(cooked.imgs), 16)


class TestEuroVLTaskEncoderSkipOnTruncation(unittest.TestCase):
    """``encode_sample`` must skip (not truncate) ANY sample whose natural length exceeds
    seq_length -- truncating risks cutting off the answer itself. EuroVLTaskEncoder opts into
    this via skip_on_truncation=True (passed to the shared base encoder).
    """

    def _make_chatml_sample(self, conversation, imgs):
        return ChatMLSample(
            __key__="overflow_sample",
            __restore_key__=(),
            __subflavor__=None,
            __subflavors__={},
            imgs=imgs,
            videos=None,
            conversation=conversation,
        )

    def test_vision_heavy_overflow_raises_skip_sample(self):
        image_token_id = 99
        # seq_length=10; 15 image-placeholder tokens alone already exceed it.
        input_ids = _with_answer([1, 2] + [image_token_id] * 15)
        processor = _make_processor(input_ids=input_ids)
        encoder = EuroVLTaskEncoder(processor=processor, seq_length=10)

        conversation = json.dumps([{"role": "user", "content": "<image>"}, {"role": "assistant", "content": "ok"}])
        sample = self._make_chatml_sample(conversation, imgs=[torch.rand(3, 4, 4)])
        with self.assertRaises(SkipSample):
            encoder.encode_sample(sample)

    def test_text_heavy_overflow_also_raises_skip_sample(self):
        """Even when vision tokens are a small fraction of the overflow, any sample needing
        truncation is skipped now -- not just vision-dominated ones (truncating text risks
        cutting off the answer, e.g. a reasoning chain that concludes at the very end)."""
        image_token_id = 99
        # seq_length=10; only 3 image-placeholder tokens, but the full sequence (13 tokens)
        # still exceeds seq_length -- would previously truncate, now skips instead.
        input_ids = _with_answer([1, 2] + [image_token_id] * 3 + list(range(20, 30)))
        processor = _make_processor(input_ids=input_ids)
        encoder = EuroVLTaskEncoder(processor=processor, seq_length=10)

        conversation = json.dumps([{"role": "user", "content": "<image>"}, {"role": "assistant", "content": "ok"}])
        sample = self._make_chatml_sample(conversation, imgs=[torch.rand(3, 4, 4)])
        with self.assertRaises(SkipSample):
            encoder.encode_sample(sample)

    def test_sample_that_already_fits_is_not_skipped(self):
        image_token_id = 99
        # seq_length=10; total length (3 image tokens + a 4-token assistant turn = 7) fits
        # without truncation -- must not be skipped.
        input_ids = _with_answer([image_token_id] * 3, close=False)
        processor = _make_processor(input_ids=input_ids)
        encoder = EuroVLTaskEncoder(processor=processor, seq_length=10)

        conversation = json.dumps([{"role": "user", "content": "<image>"}, {"role": "assistant", "content": "ok"}])
        sample = self._make_chatml_sample(conversation, imgs=[torch.rand(3, 4, 4)])
        encoded = encoder.encode_sample(sample)
        self.assertEqual(tuple(encoded.input_ids.shape), (7,))


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# Message-tree samples
# ---------------------------------------------------------------------------

_IM_START, _IM_END, _NEWLINE, _VIDEO_TOKEN = 5, 6, 7, 98
_VIDEO_TOKENS_PER_VIDEO = 4


class _WordTokenizer:
    """Deterministic word-level tokenizer: specials fixed, words get ids from 100 on."""

    pad_token_id = 0
    eos_token_id = 1
    added_tokens_decoder = {}

    def __init__(self):
        self.vocab = {"<|im_start|>": _IM_START, "<|im_end|>": _IM_END, "\n": _NEWLINE, "<video>": _VIDEO_TOKEN}

    def _ids(self, text):
        import re

        ids = []
        for piece in re.split(r"(<\|im_start\|>|<\|im_end\|>|<video>|\n| )", text):
            if piece in ("", " "):
                continue
            if piece not in self.vocab:
                self.vocab[piece] = 100 + len(self.vocab)
            ids.append(self.vocab[piece])
        return ids

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": self._ids(text)}

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]


class _FakeVideoProcessor:
    """ChatML template + joint call that expands each ``<video>`` into a fixed block of tokens."""

    video_token_id = _VIDEO_TOKEN
    image_token_id = 99

    def __init__(self):
        self.tokenizer = _WordTokenizer()
        self.calls = 0

    def apply_chat_template(self, conversation, tokenize=False):
        out = ""
        for turn in conversation:
            content = turn["content"]
            if isinstance(content, list):
                content = " ".join("<video>" if c["type"] == "video" else c["text"] for c in content)
            out += f"<|im_start|> {turn['role']}\n{content}<|im_end|>\n"
        return out

    def __call__(self, text, videos=None, return_tensors="pt", **kwargs):
        self.calls += 1
        ids = []
        for tok in self.tokenizer._ids(text):
            ids.extend([_VIDEO_TOKEN] * _VIDEO_TOKENS_PER_VIDEO if tok == _VIDEO_TOKEN else [tok])
        n_videos = len(videos) if videos else 0
        return {
            "input_ids": torch.tensor([ids]),
            "pixel_values_videos": torch.ones(n_videos * _VIDEO_TOKENS_PER_VIDEO, 3),
            "video_grid_thw": torch.tensor([[1, 2, 2]] * n_videos),
        }


def _tree_sample(branches, shared=None, key="clip_g0", videos="default"):
    tree = {
        "message_tree": True,
        "shared": shared if shared is not None else [{"role": "user", "content": "<video>"}],
        "branches": branches,
        "meta": {},
    }
    return ChatMLSample(
        __key__=key,
        __restore_key__=(),
        __subflavor__=None,
        __subflavors__={},
        imgs=None,
        videos=[[torch.rand(3, 4, 4), torch.rand(3, 4, 4)]] if videos == "default" else videos,
        conversation=json.dumps(tree),
    )


def _qa(question, answer):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


class TestEuroVLMessageTree(unittest.TestCase):
    """Message-tree samples: one shared media prefix, several independent QA branches."""

    BRANCHES = [_qa("what color", "red car"), _qa("how many", "three"), _qa("where is it", "a big road here")]

    def _encoder(self, seq_length=256, sqrt=False, root_subsegments=False):
        processor = _FakeVideoProcessor()
        encoder = EuroVLTaskEncoder(
            processor=processor,
            seq_length=seq_length,
            sqrt_loss_weighting=sqrt,
            root_subsegments=root_subsegments,
        )
        return encoder, processor

    def _supervised_text(self, processor, encoded, positions):
        inv = {v: k for k, v in processor.tokenizer.vocab.items()}
        # Supervision on label position i targets input token i + 1.
        return " ".join(inv[int(encoded.input_ids[i + 1])] for i in positions)

    def test_flat_json_list_is_not_a_tree(self):
        self.assertIsNone(EuroVLTaskEncoder._parse_message_tree(json.dumps(self.BRANCHES[0])))
        self.assertIsNone(EuroVLTaskEncoder._parse_message_tree(json.dumps({"branches": []})))
        self.assertIsNotNone(EuroVLTaskEncoder._parse_message_tree(json.dumps({"message_tree": True})))

    def test_video_encoded_once_and_tokens_appear_once(self):
        encoder, processor = self._encoder()
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        self.assertEqual(processor.calls, 1)
        self.assertEqual(int((encoded.input_ids == _VIDEO_TOKEN).sum()), _VIDEO_TOKENS_PER_VIDEO)
        self.assertEqual(tuple(encoded.visual_tensors["pixel_values_videos"].shape), (_VIDEO_TOKENS_PER_VIDEO, 3))

    def test_subsegment_ids_mark_prefix_and_branches(self):
        encoder, _ = self._encoder()
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        ids = encoded.subsegment_ids
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(ids.shape, encoded.input_ids.shape)
        im_starts = (encoded.input_ids == _IM_START).nonzero(as_tuple=True)[0].tolist()
        # Shared turn (turn 0) is attend-all, including the video; branch b starts at turn 1 + 2b.
        self.assertTrue(bool((ids[: im_starts[1]] == 10000).all()))
        for b in range(3):
            end = im_starts[3 + 2 * b] if b < 2 else len(ids)
            self.assertTrue(bool((ids[im_starts[1 + 2 * b] : end] == b).all()), f"branch {b}")

    def test_shared_user_turn_is_not_relabelled_system(self):
        """The odd-length turn list must not go through cook_chatml_sample's system heuristic."""
        encoder, processor = self._encoder()
        encoder.encode_sample(_tree_sample(self.BRANCHES))
        self.assertNotIn("system", processor.tokenizer.vocab)

    def test_loss_only_on_answers(self):
        encoder, processor = self._encoder()
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        positions = (encoded.loss_mask > 0).nonzero(as_tuple=True)[0].tolist()
        # Each answer ends with a supervised <|im_end|>: that token is EuroVL's EOS, so the
        # model has to learn to emit it (see assistant_answer_mask's supervise_turn_end).
        self.assertEqual(
            self._supervised_text(processor, encoded, positions),
            "red car <|im_end|> three <|im_end|> a big road here <|im_end|>",
        )
        self.assertTrue(bool((encoded.labels[encoded.loss_mask == 0] == -100).all()))
        # Default: no /sqrt(B) -- a tree weighs exactly what the same branches would weigh flat.
        self.assertTrue(bool((encoded.loss_mask[encoded.loss_mask > 0] == 1.0).all()))

    def test_sqrt_weighting_is_per_branch_and_flat_equivalent_by_default(self):
        """Each branch gets 1/sqrt(N_b), exactly as it would as a standalone flat sample."""
        encoder, _ = self._encoder(sqrt=True)
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        for b, n_tokens in enumerate((3, 2, 5)):  # answer tokens plus the supervised <|im_end|>
            weights = encoded.loss_mask[(encoded.subsegment_ids == b) & (encoded.loss_mask > 0)]
            self.assertEqual(len(weights), n_tokens)
            torch.testing.assert_close(weights, torch.full((n_tokens,), 1 / n_tokens**0.5))

    def test_root_subsegments_divides_by_sqrt_num_branches(self):
        encoder, _ = self._encoder(sqrt=True, root_subsegments=True)
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        for b, n_tokens in enumerate((3, 2, 5)):  # answer tokens plus the supervised <|im_end|>
            weights = encoded.loss_mask[(encoded.subsegment_ids == b) & (encoded.loss_mask > 0)]
            torch.testing.assert_close(weights, torch.full((n_tokens,), 1 / (n_tokens**0.5 * 3**0.5)))

    def test_over_length_keeps_whole_branches(self):
        encoder, _ = self._encoder()
        full = encoder.encode_sample(_tree_sample(self.BRANCHES))
        im_starts = (full.input_ids == _IM_START).nonzero(as_tuple=True)[0].tolist()
        branch2_start = im_starts[5]
        encoder, _ = self._encoder(seq_length=branch2_start + 3)  # third branch does not fit
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        self.assertEqual(len(encoded.input_ids), branch2_start)
        torch.testing.assert_close(encoded.input_ids, full.input_ids[:branch2_start])
        self.assertEqual(set(encoded.subsegment_ids.tolist()), {10000, 0, 1})
        self.assertEqual(int(encoded.labels[-1]), -100)
        self.assertEqual(float(encoded.loss_mask[-1]), 0.0)
        self.assertTrue(bool((encoded.loss_mask[encoded.loss_mask > 0] == 1.0).all()))

    def test_root_subsegments_counts_kept_branches_only(self):
        encoder, _ = self._encoder(root_subsegments=True)
        full = encoder.encode_sample(_tree_sample(self.BRANCHES))
        im_starts = (full.input_ids == _IM_START).nonzero(as_tuple=True)[0].tolist()
        encoder, _ = self._encoder(seq_length=im_starts[5] + 3, root_subsegments=True)
        encoded = encoder.encode_sample(_tree_sample(self.BRANCHES))
        self.assertEqual(set(encoded.subsegment_ids.tolist()), {10000, 0, 1})
        self.assertTrue(bool((encoded.loss_mask[encoded.loss_mask > 0] == 1 / 2**0.5).all()))

    def test_skip_when_no_branch_fits(self):
        encoder, _ = self._encoder(seq_length=8)
        with self.assertRaises(SkipSample):
            encoder.encode_sample(_tree_sample(self.BRANCHES))

    def test_media_placeholder_in_branch_raises(self):
        encoder, _ = self._encoder()
        with self.assertRaises(ValueError):
            encoder.encode_sample(_tree_sample([_qa("<video> what", "red")]))

    def test_turn_count_mismatch_raises(self):
        encoder, _ = self._encoder()
        # An extra <|im_start|> inside a question breaks the one-per-turn assumption.
        with self.assertRaisesRegex(ValueError, "im_start"):
            encoder.encode_sample(_tree_sample([_qa("what <|im_start|> color", "red")]))

    def test_branch_without_supervised_tokens_raises(self):
        encoder, _ = self._encoder()
        with self.assertRaisesRegex(ValueError, "branch 0"):
            encoder.encode_sample(_tree_sample([_qa("what", "")]))

    def test_packing_carries_subsegment_ids(self):
        encoder, _ = self._encoder(seq_length=256)
        tree = encoder.encode_sample(_tree_sample(self.BRANCHES))
        flat = encoder.encode_sample(
            ChatMLSample(
                __key__="flat",
                __restore_key__=(),
                __subflavor__=None,
                __subflavors__={},
                imgs=None,
                videos=None,
                conversation=json.dumps(_qa("hello", "hi there")),
            )
        )
        self.assertIsNone(getattr(flat, "subsegment_ids", None))

        packed = encoder.pack_selected_samples([flat, tree])
        n_flat = len(flat.input_ids)
        self.assertTrue(bool((packed.subsegment_ids[:n_flat] == 10000).all()))
        torch.testing.assert_close(packed.subsegment_ids[n_flat:], tree.subsegment_ids)

        out = encoder.encode_batch(encoder.batch([packed]))
        self.assertEqual(tuple(out["subsegment_ids"].shape), (1, 256))
        self.assertTrue(bool((out["subsegment_ids"][0, len(packed.input_ids) :] == 10000).all()))

        flat_only = encoder.encode_batch(encoder.batch([encoder.pack_selected_samples([flat])]))
        self.assertIsNone(flat_only["subsegment_ids"])


class TestEuroVLPixelDtype(unittest.TestCase):
    """``pixel_dtype`` stores pixels in the vision dtype as soon as the processor returns them."""

    def _proc_output(self):
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "pixel_values": torch.randn(8, 588),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
            "pixel_values_videos": torch.randn(18, 588),
            "video_grid_thw": torch.tensor([[2, 3, 3]]),
        }

    def test_pixels_cast_grids_untouched(self):
        encoder = EuroVLTaskEncoder(processor=_make_processor(), pixel_dtype=torch.bfloat16)
        out = encoder._collect_visual_tensors(self._proc_output())
        self.assertEqual(out["pixel_values"].dtype, torch.bfloat16)
        self.assertEqual(out["pixel_values_videos"].dtype, torch.bfloat16)
        self.assertEqual(out["image_grid_thw"].dtype, torch.int64)
        self.assertEqual(out["video_grid_thw"].dtype, torch.int64)

    def test_values_match_the_models_own_cast(self):
        # The model runs ``pixel_values.to(params_dtype)`` first thing; casting earlier in the
        # loader must hand it bit-identical values.
        proc_output = self._proc_output()
        encoder = EuroVLTaskEncoder(processor=_make_processor(), pixel_dtype=torch.bfloat16)
        out = encoder._collect_visual_tensors(proc_output)
        for key in ("pixel_values", "pixel_values_videos"):
            self.assertTrue(torch.equal(out[key], proc_output[key].to(torch.bfloat16)))
            self.assertTrue(torch.equal(out[key].to(torch.bfloat16), proc_output[key].to(torch.bfloat16)))

    def test_none_keeps_processor_dtype(self):
        encoder = EuroVLTaskEncoder(processor=_make_processor())
        out = encoder._collect_visual_tensors(self._proc_output())
        self.assertEqual(out["pixel_values"].dtype, torch.float32)
        self.assertEqual(out["pixel_values_videos"].dtype, torch.float32)

    def test_missing_keys_are_fine(self):
        encoder = EuroVLTaskEncoder(processor=_make_processor(), pixel_dtype=torch.bfloat16)
        self.assertEqual(encoder._collect_visual_tensors({"input_ids": torch.tensor([[1]])}), {})

    def test_message_tree_path_is_cast(self):
        encoder = EuroVLTaskEncoder(processor=_FakeVideoProcessor(), seq_length=256, pixel_dtype=torch.bfloat16)
        encoded = encoder.encode_sample(_tree_sample(TestEuroVLMessageTree.BRANCHES))
        self.assertEqual(encoded.visual_tensors["pixel_values_videos"].dtype, torch.bfloat16)

    def test_flat_path_is_cast(self):
        processor = _make_processor()
        processor.return_value = {**processor.return_value, "pixel_values": torch.randn(4, 588)}
        encoder = EuroVLTaskEncoder(processor=processor, pixel_dtype=torch.bfloat16)
        crude = {
            "__key__": "k",
            "__restore_key__": (),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": json.dumps([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]),
        }
        encoded = encoder.encode_sample(encoder._cook(crude))
        self.assertEqual(encoded.visual_tensors["pixel_values"].dtype, torch.bfloat16)

    def test_encoder_with_dtype_pickles(self):
        # The encoder is sent to dataloader workers.
        import pickle

        encoder = EuroVLTaskEncoder(processor=_FakeVideoProcessor(), pixel_dtype=torch.bfloat16)
        self.assertEqual(pickle.loads(pickle.dumps(encoder)).pixel_dtype, torch.bfloat16)


class TestRestoreKeyCarried(unittest.TestCase):
    """Encoded samples must carry the input's energon restore key: a resumed packed run rebuilds the
    packing buffer from these keys (job 2474616 crashed with a None key before the field existed)."""

    def test_message_tree_sample_keeps_restore_key(self):
        sample = _tree_sample(TestEuroVLMessageTree.BRANCHES)
        sample.__restore_key__ = ("Webdataset", "shard-000003.tar", 17)
        encoded = EuroVLTaskEncoder(processor=_FakeVideoProcessor(), seq_length=256).encode_sample(sample)
        self.assertEqual(encoded.__restore_key__, ("Webdataset", "shard-000003.tar", 17))

    def test_flat_sample_keeps_restore_key(self):
        encoder = EuroVLTaskEncoder(processor=_make_processor())
        crude = {
            "__key__": "k",
            "__restore_key__": ("Webdataset", "shard-000001.tar", 5),
            "__subflavor__": None,
            "__subflavors__": {},
            "json": json.dumps([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]),
        }
        encoded = encoder.encode_sample(encoder._cook(crude))
        self.assertEqual(encoded.__restore_key__, ("Webdataset", "shard-000001.tar", 5))
