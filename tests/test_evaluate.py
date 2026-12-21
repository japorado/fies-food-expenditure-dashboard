"""The evaluation script runs end to end and ranks models sensibly."""

import pytest

from src.evaluate import run_experiments, to_markdown
from src.modeling import PROCESSED_PATH, load_processed


@pytest.mark.skipif(not PROCESSED_PATH.exists(), reason="cleaned data not present")
def test_run_experiments_on_a_sample():
    df = load_processed().sample(6000, random_state=0)
    results = run_experiments(df, row_limit=3000)
    assert len(results) == 6
    by_name = results.set_index("model")["r2"]
    baseline = by_name["Mean baseline (predict the average)"]
    linear = by_name["Linear, shipped features, all rows"]
    assert linear > baseline + 0.3
    assert "| Model | Rows |" in to_markdown(results)
