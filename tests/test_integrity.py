"""Integrity checks for independent deployment and language entry points."""
import hashlib
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SourceIntegrity(unittest.TestCase):
    def test_isolated_deployment_sources(self):
        base = ROOT / "hardware/haptic_models_local_e1"
        sources = {
            "src_clean/models/generator.py": "eb7f64aadaf4d41c7630013863883754ecd9bcfe81c4432dadc7ff2a35bc4360",
            "src_clean/models/codec_base.py": "dad7a3d10e1bc4a32fc59e2d8ef42fd2923911d7d41680467496329277d845dc",
            "src_clean/models/codec_shared_high.py": "04bf36c6eddfcd90c62a3607fd72cdfe2e26c06777a00b7f1668c287ad66f434",
            "src_clean/models/final_codec_adapter.py": "27902ba8bbb27ae478210ba0925a60c11c321068d103b1dc9641837f17a91c28",
            "src_clean/models/prompt_semantic_adapter.py": "5d87c12662bd9f655526367105cc40b332359b89038e330e2252087739d9635d",
            "src_clean/utils/portable_torch_load.py": "b7c1c5d8998947b9a5367fa4ea7e5b30f0c966b6ac9078467e522eb0438603eb",
            "src_clean/data/dataset.py": "fa07494ded4d1c379dcd4addf2c4d3cf250fbe8dda2b8e15d7754e20ea379b0f",
            "workspace/experiments/chapter4_20261108/formal_baselines_20261110/baseline_models.py": "847c2b99afacac9510006af706fd9ae4da267a719c8e08d61101f89750ecf112",
            "workspace/experiments/chapter4_20261108/formal_baselines_20261110/train_formal.py": "93d9441bffc2949496608292753f190e861f1f12c9804d9d8d0f6dd432c0039c",
        }
        self.assertEqual(len(sources), 9)
        for name, expected in sources.items():
            with self.subTest(source=name):
                self.assertEqual(
                    hashlib.sha256((base / name).read_bytes()).hexdigest(), expected
                )

    def test_study_parser(self):
        entry = ROOT / "src_clean/pipelines/train_final_slide_friction_grounding.py"
        self.assertEqual(
            hashlib.sha256(entry.read_bytes()).hexdigest(),
            "10083a474e2c4279da5d4b29c8f46fc290ad2027193bd33748baa4da126717ca",
        )
