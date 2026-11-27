"""Central path configuration for the project. Output paths are defined relative to the
repository root. Per server policy, models and datasets are stored outside the home
directory under the shared /share/awang volume rather than inside the repo."""

from pathlib import Path

# Locate root path
ROOT = Path(__file__).parent.parent

# Shared storage root (server policy: models/datasets live here, not under $HOME)
SHARE_ROOT = Path("/share/awang")

# SET PATHS
PATH_API_KEYS = ROOT / "api_keys"
PATH_HF_CACHE = SHARE_ROOT / "models"
PATH_OFFLOAD = SHARE_ROOT / "llm-moral-distractors-working" / "offload"

PATH_DATA = ROOT / "data"
PATH_SCENARIOS = PATH_DATA / "scenarios"
PATH_DISTRACTORS = PATH_DATA / "distractors"
PATH_RESULTS = PATH_DATA / "responses"
PATH_CSV_RESULTS = PATH_DATA / "csv_results"
PATH_BATCH = PATH_DATA / "batch"
PATH_ANALYSIS_RESULTS = PATH_DATA / "analysis_results"
PATH_FIG = ROOT / "fig"
