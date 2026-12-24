import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(not (ROOT / "data" / "gb_mid_apx_prices.csv").exists()
                    or not (ROOT / "results" / "qaoa_angles.json").exists(),
                    reason="needs the downloaded prices and trained angles")
def test_hardware_script_runs_on_device_model():
    os.chdir(ROOT)
    import run_ibm
    s = run_ibm.main(["--fake", "--p", "1", "--shots", "500"])
    assert 0 <= s["p_opt"] <= 1
