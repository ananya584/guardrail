import importlib
import os
import pathlib
import sys
import unittest


SERVICE_DIR = pathlib.Path(__file__).resolve().parent


def load_module_with_env(module_name: str, **env: str):
    for key, value in env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    if str(SERVICE_DIR) not in sys.path:
        sys.path.insert(0, str(SERVICE_DIR))

    for loaded_name in ("app", "model", "cost_forecast_model", "auth"):
        sys.modules.pop(loaded_name, None)

    return importlib.import_module(module_name)


class SessionMLRuntimeTests(unittest.TestCase):
    def test_production_runtime_requires_model_artifacts(self) -> None:
        model_module = load_module_with_env(
            "model",
            SESSION_ML_RUNTIME_ENV="production",
            SESSION_ML_SKIP_TF_BUILD="true",
            SESSION_ML_ALLOW_SEED_BOOTSTRAP="false",
            SESSION_ML_ALLOW_RUNTIME_TRAINING="false",
        )

        boot_status = model_module.detector.get_boot_status()
        self.assertFalse(boot_status["ready"])
        self.assertIn("seed bootstrap disabled", boot_status["reason"])

    def test_runtime_training_disabled_in_production_by_default(self) -> None:
        model_module = load_module_with_env(
            "model",
            SESSION_ML_RUNTIME_ENV="production",
            SESSION_ML_SKIP_TF_BUILD="true",
            SESSION_ML_ALLOW_SEED_BOOTSTRAP="false",
            SESSION_ML_ALLOW_RUNTIME_TRAINING="false",
        )

        self.assertFalse(model_module.allow_runtime_training())

    def test_cost_forecast_also_requires_artifacts_in_production(self) -> None:
        forecast_module = load_module_with_env(
            "cost_forecast_model",
            SESSION_ML_RUNTIME_ENV="production",
            SESSION_ML_SKIP_TF_BUILD="true",
            SESSION_ML_ALLOW_SEED_BOOTSTRAP="false",
        )

        boot_status = forecast_module.forecaster.get_boot_status()
        self.assertFalse(boot_status["ready"])
        self.assertIn("seed bootstrap disabled", boot_status["reason"])

    def test_non_prod_can_disable_seed_bootstrap_explicitly(self) -> None:
        model_module = load_module_with_env(
            "model",
            SESSION_ML_RUNTIME_ENV="development",
            SESSION_ML_SKIP_TF_BUILD="true",
            SESSION_ML_ALLOW_SEED_BOOTSTRAP="false",
        )

        boot_status = model_module.detector.get_boot_status()
        self.assertFalse(boot_status["ready"])
        self.assertIn("seed bootstrap disabled", boot_status["reason"])


if __name__ == "__main__":
    unittest.main()
