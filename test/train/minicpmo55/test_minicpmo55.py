import unittest

import torch

from lmms_engine.datasets.collator.minicpmo55_collator import MiniCPMO55Collator
from lmms_engine.datasets.processor.minicpmo55_timeline import TimelineError, schedule


class _FakeProcessor:
    pad_token_id = 0


class TestTimelineSchedule(unittest.TestCase):
    def test_listen_and_speak_per_unit(self):
        units = schedule(
            [
                {"time": 0, "type": "listen"},
                {"time": 1, "type": "speak", "text": "hi", "codes": [1, 2]},
                {"time": 1, "type": "tool_call", "name": "clock", "call_id": "c1", "arguments": {}},
            ],
            count=2,
        )
        self.assertEqual(len(units), 2)
        self.assertEqual(len(units[0]["listen"]), 1)
        self.assertEqual(len(units[1]["speak"]), 1)
        self.assertEqual(len(units[1]["tool_call"]), 1)

    def test_missing_decision_is_rejected(self):
        with self.assertRaises(TimelineError):
            schedule([{"time": 0, "type": "listen"}], count=2)

    def test_interrupt_requires_listen(self):
        with self.assertRaises(TimelineError):
            schedule([{"time": 0, "type": "interrupt"}], count=1)

    def test_timeline_token_constants(self):
        from lmms_engine.datasets.processor import minicpmo55_timeline as tl

        self.assertEqual(tl.AUDIO_EOS, 6561)
        self.assertEqual((tl.LISTEN, tl.SPEAK, tl.NO_ACTION), (248102, 248103, 248163))
        self.assertEqual((tl.IM_START, tl.IM_END, tl.UNIT_OPEN, tl.UNIT_CLOSE), (248045, 248046, 248094, 248095))


class TestMiniCPMO55Collator(unittest.TestCase):
    def _item(self, with_audio=True, with_speech=False):
        item = {
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "labels": torch.tensor([-100, 2, 3], dtype=torch.long),
            "pixel_values": [torch.zeros(3, 16, 16)],
            "tgt_sizes": torch.tensor([[1, 1]], dtype=torch.long),
            "image_bound": torch.tensor([[0, 1]], dtype=torch.long),
            "audio_features": torch.zeros(2, 80, 10) if with_audio else None,
            "audio_feature_lens": torch.tensor([5, 5], dtype=torch.long)
            if with_audio
            else torch.zeros(0, dtype=torch.long),
            "audio_bounds": torch.tensor([[1, 2]], dtype=torch.long)
            if with_audio
            else torch.zeros(0, 2, dtype=torch.long),
        }
        if with_speech:
            item["speech_turns"] = [
                {
                    "positions": torch.tensor([2], dtype=torch.long),
                    "sizes": [1],
                    "times": [1.0],
                    "first": True,
                    "codes": torch.tensor([7, 6561], dtype=torch.long),
                }
            ]
        return item

    def test_pads_and_groups_modalities(self):
        collator = MiniCPMO55Collator(_FakeProcessor())
        batch = collator([self._item(), self._item(with_speech=True)])
        self.assertEqual(tuple(batch["input_ids"].shape), (2, 3))
        self.assertTrue(torch.equal(batch["labels"][0], torch.tensor([-100, 2, 3])))
        self.assertTrue(torch.equal(batch["attention_mask"], torch.ones(2, 3, dtype=torch.long)))
        self.assertEqual(len(batch["pixel_values"]), 2)
        self.assertEqual(tuple(batch["audio_features"].shape), (4, 80, 10))
        self.assertEqual(batch["audio_features"].dtype, torch.float32)
        self.assertEqual(len(batch["speech_turns"]), 2)
        self.assertEqual(batch["speech_turns"][0], [])

    def test_no_audio_batch(self):
        collator = MiniCPMO55Collator(_FakeProcessor())
        batch = collator([self._item(with_audio=False)])
        self.assertIsNone(batch["audio_features"])


class TestLoraConfigArgument(unittest.TestCase):
    def test_lora_config_default(self):
        from lmms_engine.train.config import TrainingArguments

        field = TrainingArguments.__dataclass_fields__["lora_config"]
        self.assertIsNone(field.default)


if __name__ == "__main__":
    unittest.main()
