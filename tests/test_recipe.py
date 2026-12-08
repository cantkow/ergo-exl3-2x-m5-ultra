"""Unit tests for the 2x M5 Ultra Amazon Ergo TB5 RDMA recipe."""
from __future__ import annotations

import os
import unittest
from unittest import mock

from mac.__main__ import _extra_tf_env, _resolve_binary, _serve_cmd
from mac.config import Config


class TestRecipeConfig(unittest.TestCase):
    def test_load_and_validate_defaults(self) -> None:
        cfg = Config.load()
        self.assertEqual(cfg.validate(), [])
        self.assertEqual(cfg.raw["model"]["served_name"], "amazon-ergo")
        self.assertTrue(cfg.raw["serve"]["drafts"])
        self.assertTrue(cfg.raw["serve"]["thinking"])

    def test_rank_json_symmetry(self) -> None:
        cfg = Config.load()
        r0 = cfg.rank_json(0)
        r1 = cfg.rank_json(1)
        self.assertEqual(r0["rank"], 0)
        self.assertEqual(r1["rank"], 1)
        self.assertEqual(r0["links"][0]["peer"], 1)
        self.assertEqual(r1["links"][0]["peer"], 0)
        self.assertTrue(r0["links"][0]["via"].endswith("/" + cfg.raw["cluster"]["rank1_rdma_ip"]))
        self.assertTrue(r1["links"][0]["via"].endswith("/" + cfg.raw["cluster"]["rank0_rdma_ip"]))

    def test_serve_cmd_with_drafter_and_reference_profile(self) -> None:
        with mock.patch.dict(os.environ, {"DRAFTER_DIR": "/models/Ergo-dspark"}):
            cfg = Config.load()
        cmd = _serve_cmd(cfg, "/bin/tf", "/models/Ergo", "/tmp/r0.json", 0)
        self.assertIn("--drafter", cmd)
        self.assertIn("/models/Ergo-dspark", cmd)
        self.assertNotIn("--no-drafts", cmd)
        self.assertIn("--speed-up", cmd)

        cfg.raw["serve"]["profile"] = "reference"
        ref_cmd = _serve_cmd(cfg, "/bin/tf", "/models/Ergo", "/tmp/r0.json", 0)
        self.assertIn("--no-drafts", ref_cmd)
        self.assertNotIn("--drafter", ref_cmd)

    def test_resolve_binary_default_path(self) -> None:
        cfg = Config.load()
        self.assertTrue(_resolve_binary(cfg).endswith("/zig-out/native/bin/tensorfold-native"))

    def test_validate_temperature_bounds(self) -> None:
        cfg = Config.load()
        cfg.raw["serve"]["temperature"] = "0.7"
        self.assertEqual(cfg.validate(), [])

        cfg.raw["serve"]["temperature"] = "-0.5"
        errs = cfg.validate()
        self.assertEqual(len(errs), 1)
        self.assertIn("temperature", errs[0])

        cfg.raw["serve"]["temperature"] = "not-a-number"
        errs = cfg.validate()
        self.assertEqual(len(errs), 1)
        self.assertIn("temperature", errs[0])

    def test_extra_tf_env_and_quant_validation(self) -> None:
        cfg = Config.load()
        env = _extra_tf_env(cfg, {"TF_ERGO_KV_QUANT": "i8", "UNRELATED": "1"})
        self.assertEqual(env["TF_ERGO_DENSE_QUANT"], "q4_64")
        self.assertEqual(env["TF_ERGO_KV_QUANT"], "i8")
        self.assertNotIn("UNRELATED", env)

        # Process env overrides recipe.toml extra_env
        env2 = _extra_tf_env(cfg, {"TF_ERGO_DENSE_QUANT": "bf16"})
        self.assertEqual(env2["TF_ERGO_DENSE_QUANT"], "bf16")

        cfg.raw["serve"]["extra_env"] = "TF_ERGO_DENSE_QUANT=q4_64 TF_ERGO_KV_QUANT=i8"
        self.assertEqual(cfg.validate(), [])

        cfg.raw["serve"]["extra_env"] = "TF_ERGO_DENSE_QUANT=bogus"
        errs = cfg.validate()
        self.assertEqual(len(errs), 1)
        self.assertIn("TF_ERGO_DENSE_QUANT", errs[0])

        cfg.raw["serve"]["extra_env"] = "TF_ERGO_KV_QUANT=fp4"
        errs = cfg.validate()
        self.assertEqual(len(errs), 1)
        self.assertIn("TF_ERGO_KV_QUANT", errs[0])


if __name__ == "__main__":
    unittest.main()
