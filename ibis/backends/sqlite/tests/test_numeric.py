from __future__ import annotations

import pandas as pd
import pandas.testing as tm
import pytest
from pytest import param

import ibis


def test_divide_precision(con):
    df = pd.DataFrame({"a": [10, 20, 30], "b": [2, 3, 4], "c": [5, 10, 15]})

    t = ibis.memtable(df)

    expr = (t.a + t.b) * t.c - t.a / t.b

    actual = con.execute(expr).squeeze()

    expected = pd.Series([55.0, 223.333, 502.5])

    tm.assert_series_equal(
        actual, expected, check_exact=False, check_names=False, atol=0.001
    )


@pytest.mark.parametrize(
    ("digits", "expected"),
    [
        param(-1, [1230.0, -1250.0, 50.0], id="tens"),
        param(-2, [1200.0, -1300.0, 0.0], id="hundreds"),
    ],
)
@pytest.mark.parametrize("column", ["x", "i"])
def test_round_negative_digits(con, column, digits, expected):
    t = ibis.memtable(
        {"x": [1234.5678, -1250.0, 49.9], "i": [1234, -1250, 49], "d": [digits] * 3}
    )

    literal = con.execute(t[column].round(digits)).tolist()
    assert literal == expected

    columnar = con.execute(t[column].round(t.d)).tolist()
    assert columnar == expected
