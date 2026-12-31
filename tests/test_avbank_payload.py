"""Exercise the real AV-bank wrapper without a ComfyUI install or model weights."""

import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


PROBE = Path(__file__).resolve().parents[1] / "h3_avbank_probe.py"


def wrap(payload):
    class H3:
        def extra_conds(self, **kwargs):
            return {"minimax_payload": SimpleNamespace(cond=payload)}

    comfy = ModuleType("comfy")
    base = comfy.model_base = ModuleType("comfy.model_base")
    base.MiniMaxH3 = H3
    modules = {"comfy": comfy, "comfy.model_base": base,
               "node_helpers": ModuleType("node_helpers")}
    with patch.dict(sys.modules, modules):
        runpy.run_path(str(PROBE))
    return H3().extra_conds


class TestAVBank(unittest.TestCase):
    def test_native_merge_keeps_audio_anchor_before_multiple_refs(self):
        start, still = object(), object()
        tail, a, b = (SimpleNamespace(ticks=n) for n in (33, 136, 152))
        audio = [tail, a, b]
        video = [start, still]
        payload = {"cond_video_latents": video, "cond_audio_latents": audio}
        wrap(payload)(
            minimax_keyframes=[{"latent": start}, {"audio_latent": tail}],
            minimax_refs=[{"audio_latent": a}, {"latent": still}, {"audio_latent": b}],
            minimax_frame_count=192,
        )
        # PackedLayout reserves one row per channel per tick.
        self.assertEqual(2 * sum(x.ticks for x in payload["cond_audio_latents"]), 642)
        self.assertIs(payload["cond_audio_latents"], audio)
        self.assertIs(payload["cond_video_latents"], video)
        self.assertEqual(payload["frame_count"], 192)

    def test_incomplete_or_misordered_native_merge_still_gets_repaired(self):
        start, still, voice = object(), object(), object()
        for video in ([still], [still, start]):
            with self.subTest(video=video):
                payload = {"cond_video_latents": video, "frame_count": 12}
                wrap(payload)(
                    minimax_keyframes=[{"latent": start}],
                    minimax_refs=[{"latent": still}, {"audio_latent": voice}],
                )
                self.assertEqual(payload["cond_video_latents"], [start, still])
                self.assertEqual(payload["cond_audio_latents"], [voice])
                self.assertEqual(payload["frame_count"], 12)

    def test_complete_video_does_not_hide_a_missing_audio_ref(self):
        start, still, voice = object(), object(), object()
        payload = {"cond_video_latents": [start, still]}
        wrap(payload)(
            minimax_keyframes=[{"latent": start}],
            minimax_refs=[{"latent": still}, {"audio_latent": voice}],
        )
        self.assertEqual(payload["cond_audio_latents"], [voice])

    def test_one_mechanism_passes_through(self):
        for key in ("minimax_keyframes", "minimax_refs"):
            with self.subTest(key=key):
                payload = {"frame_count": 7}
                wrap(payload)(**{key: [{"latent": object()}]}, minimax_frame_count=8)
                self.assertEqual(payload, {"frame_count": 7})
