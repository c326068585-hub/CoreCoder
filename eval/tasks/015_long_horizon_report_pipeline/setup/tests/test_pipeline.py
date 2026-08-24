import pytest

from aggregate import aggregate_by_category
from records import load_records, parse_record


def test_parse_valid_line():
    assert parse_record("sales,12.5") == ("sales", 12.5)


def test_parse_invalid_lines():
    assert parse_record("") is None
    assert parse_record("no-comma") is None
    assert parse_record("a,b,c") is None
    assert parse_record(",5") is None
    assert parse_record("sales,abc") is None
    assert parse_record("sales,-1") is None


def test_load_records_skips_invalid():
    text = "sales,10\nno-comma\nsales,abc\nops,5\n"
    assert load_records(text) == [("sales", 10.0), ("ops", 5.0)]


def test_aggregate_sums_amounts():
    records = [("sales", 10.0), ("ops", 5.0), ("sales", 20.0)]
    agg = aggregate_by_category(records)
    assert agg["sales"]["total"] == pytest.approx(30.0)
    assert agg["sales"]["count"] == 2
    assert agg["ops"]["total"] == pytest.approx(5.0)
