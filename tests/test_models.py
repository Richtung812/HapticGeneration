"""CPU interface checks, with synthetic inputs and no trained weights."""
import unittest
import torch

from src_clean.models.codec_shared_high import SharedHighExperiment3Codec
from src_clean.models.generator import SemanticHapticGeneratorV1
from src_clean.models.prompt_semantic_adapter import MaskAwarePromptSemanticAdapter


class ModelInterfaces(unittest.TestCase):
    @torch.no_grad()
    def test_all_actions(self):
        torch.manual_seed(2026)
        torch.set_num_threads(1)
        actions = torch.arange(3)
        levels = torch.ones(3, 8, 3) / 3
        adapter = MaskAwarePromptSemanticAdapter().eval()
        semantics = adapter(levels, torch.ones(3, 8))["generator_semantic"]
        self.assertEqual(tuple(semantics.shape), (3, 10))
        generator = SemanticHapticGeneratorV1().eval()
        prediction = generator(semantics, actions, torch.zeros(3, 16), torch.ones(3, 16))
        self.assertEqual(tuple(prediction["z_material"].shape), (3, 128))
        self.assertEqual(tuple(prediction["z_low"].shape), (3, 128, 40))
        codec = SharedHighExperiment3Codec().eval()
        x = torch.zeros(3, 6, 5000)
        time = (torch.arange(5000)[None, :] < torch.tensor([4096, 3000, 5000])[:, None]).float()
        channels = torch.tensor([[1,0,1,0,0,0], [1,0,0,1,1,1], [1,1,0,1,1,1]]).float()
        result, factors = codec(x, time, channels, actions)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())
        self.assertEqual(tuple(factors["z_high"].shape), (3, 64, 160))
        for key in ("z_low", "z_material"):
            self.assertEqual(factors[key].shape, prediction[key].shape)
            self.assertTrue(torch.isfinite(prediction[key]).all())
