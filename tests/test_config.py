from cointegration.config import CACHE_DIR, OUTPUT_DIR, PLOTS_DIR, PROJECT_ROOT


def test_project_paths_exist_or_are_creatable():
    assert PROJECT_ROOT.is_dir()
    assert OUTPUT_DIR.name == "output"
    assert PLOTS_DIR == OUTPUT_DIR / "plots"
    assert CACHE_DIR == PROJECT_ROOT / "data" / "cache"
