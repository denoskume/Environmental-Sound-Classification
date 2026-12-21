"""Check live chart values, consistent geometry and compact labels."""
import pandas as pd
import pytest
from app.charts import live_sensitivity, PAIR_HEIGHT


@pytest.mark.parametrize("prompts,classes", [(2, 5), (15, 50)])
def test_live_sensitivity(prompts, classes):
    """Check comparison geometry and scores across small and large label sets."""
    names = {f"p{i}": f"Prompt {i}" for i in range(prompts)}
    labels = [f"long environmental sound {i}" for i in range(classes)]
    rows = []
    for key in names:
        for i, label in enumerate(labels):
            rows.append({"strategy": key, "predicted_class": label, "rank": i+1,
                         "similarity": .4-i*.015})
    matrix, bar, winners = live_sensitivity(pd.DataFrame(rows), names)
    assert matrix.layout.height == bar.layout.height == PAIR_HEIGHT
    assert matrix.layout.xaxis.tickangle == matrix.layout.yaxis.tickangle == 0
    assert bar.layout.xaxis.tickangle == bar.layout.yaxis.tickangle == 0
    assert len(matrix.data[0].y) == min(classes, 10)
    assert len(matrix.data[0].x) == prompts
    assert matrix.data[0].zmin == -matrix.data[0].zmax
    assert list(bar.data[0].x) == pytest.approx([.015]*prompts)
    assert winners["Prompt ID"].is_unique
    assert len(set(matrix.data[0].y)) == min(classes, 10)
    assert len(set(matrix.layout.yaxis.ticktext)) == min(classes, 10)
    assert len([label for label in matrix.layout.xaxis.ticktext if label]) <= 5
    assert matrix.data[0].z[0][0] == pytest.approx(.4)
