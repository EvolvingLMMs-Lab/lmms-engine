#!/usr/bin/env python3
"""Registration smoke tests for the MiniCPM-o 5.5 integration."""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root / "src"))


def _transformers_support_55() -> bool:
    from lmms_engine.utils.import_utils import (
        is_transformers_version_greater_or_equal_to,
    )

    return is_transformers_version_greater_or_equal_to("5.20.0")


def test_file_structure() -> bool:
    required = [
        project_root / "src" / "lmms_engine" / "models" / "minicpmo55" / "__init__.py",
        project_root / "src" / "lmms_engine" / "models" / "minicpmo55" / "modeling_minicpmo.py",
        project_root / "src" / "lmms_engine" / "models" / "minicpmo55" / "minicpmo55_for_training.py",
        project_root / "src" / "lmms_engine" / "models" / "minicpmo55" / "processing_minicpmo.py",
        project_root / "src" / "lmms_engine" / "datasets" / "processor" / "minicpmo55_processor.py",
        project_root / "src" / "lmms_engine" / "datasets" / "processor" / "minicpmo55_timeline.py",
        project_root / "src" / "lmms_engine" / "datasets" / "iterable" / "minicpmo55_iterable_dataset.py",
        project_root / "src" / "lmms_engine" / "datasets" / "iterable" / "minicpmo55_timeline_iterable_dataset.py",
        project_root / "src" / "lmms_engine" / "datasets" / "collator" / "minicpmo55_collator.py",
        project_root / "examples" / "minicpmo55" / "example_config.yaml",
        project_root / "examples" / "minicpmo55" / "timeline_config.yaml",
        project_root / "docs" / "models" / "minicpmo55.md",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        print("❌ Missing files:", missing)
        return False
    print("✅ file structure")
    return True


def test_lmms_engine_imports() -> bool:
    if not _transformers_support_55():
        print("⏭️ skipped lmms_engine 5.5 imports (requires transformers>=5.20)")
        return True
    try:
        from lmms_engine.datasets.collator.minicpmo55_collator import (  # noqa: F401
            MiniCPMO55Collator,
        )
        from lmms_engine.datasets.iterable.minicpmo55_iterable_dataset import (  # noqa: F401
            MiniCPMO55IterableDataset,
        )
        from lmms_engine.datasets.iterable.minicpmo55_timeline_iterable_dataset import (  # noqa: F401
            MiniCPMO55TimelineIterableDataset,
        )
        from lmms_engine.datasets.processor.minicpmo55_processor import (  # noqa: F401
            MiniCPMO55DataProcessor,
        )
        from lmms_engine.models.minicpmo55 import (  # noqa: F401
            MiniCPMO55Config,
            MiniCPMO55ForTraining,
            MiniCPMOProcessor,
        )
    except ImportError as e:
        print(f"❌ lmms_engine import failed: {e}")
        return False
    print("✅ lmms_engine imports")
    return True


def test_model_registration() -> bool:
    if not _transformers_support_55():
        print("⏭️ skipped model registration (requires transformers>=5.20)")
        return True
    from transformers import AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    from lmms_engine.models.minicpmo55 import MiniCPMO55Config, MiniCPMO55ForTraining

    if "minicpmo55" not in CONFIG_MAPPING:
        print("❌ minicpmo55 not registered in AutoConfig")
        return False
    if MiniCPMO55Config not in AutoModelForCausalLM._model_mapping.keys():
        print("❌ MiniCPMO55Config not in AutoModelForCausalLM mapping")
        return False
    if AutoModelForCausalLM._model_mapping.get(MiniCPMO55Config, None) is not MiniCPMO55ForTraining:
        print("❌ MiniCPMO55Config does not map to MiniCPMO55ForTraining")
        return False
    print("✅ model registration")
    return True


def test_dataset_registration() -> bool:
    import lmms_engine.datasets  # noqa: F401  (registers datasets)
    import lmms_engine.models  # noqa: F401  (registers the 5.5 processor on transformers>=5.20)
    from lmms_engine.mapping_func import DATAPROCESSOR_MAPPING, DATASET_MAPPING

    ok = True
    for name in ("minicpmo55_iterable", "minicpmo55_timeline_iterable"):
        if name not in DATASET_MAPPING:
            print(f"❌ dataset {name} not registered")
            ok = False
    if _transformers_support_55() and "minicpmo55" not in DATAPROCESSOR_MAPPING:
        print("❌ processor minicpmo55 not registered")
        ok = False
    if ok:
        print("✅ dataset/processor registration")
    return ok


def main() -> bool:
    results = [
        test_file_structure(),
        test_lmms_engine_imports(),
        test_model_registration(),
        test_dataset_registration(),
    ]
    print(f"\n{'✅ ALL PASSED' if all(results) else '❌ SOME FAILED'} ({sum(results)}/{len(results)})")
    return all(results)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
