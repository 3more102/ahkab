"""Regression tests for case-insensitive result mappings."""
from ahkab.results import case_insensitive_dict


def test_case_variant_updates_replace_same_key():
    result = case_insensitive_dict()
    result.update({"V(out)": 1, "I(R1)": 2})
    result.update({"v(OUT)": 3, "i(r1)": 4})
    assert len(result) == 2
    assert result.keys() == ["V(out)", "I(R1)"]
    assert result.values() == [3, 4]
    assert result["V(OUT)"] == result.get("v(out)") == 3
    assert result["i(R1)"] == 4


def test_case_variant_updates_in_single_mapping():
    result = case_insensitive_dict()
    result.update({"a": 1, "A": 2, "B": 3, "b": 4})
    assert result.items() == [("a", 2), ("B", 4)]
    result.update([("A", 5), ("C", 6), ("c", 7)])
    assert result.items() == [("a", 5), ("B", 4), ("C", 7)]
    assert result.has_key("c")
    assert result.get("missing", None) is None


def test_distinct_keys_preserve_order():
    result = case_insensitive_dict()
    result.update({"V1": 1, "V2": 2})
    result.update({"V1": 3, "V3": 4})
    assert list(result) == ["V1", "V2", "V3"]
    assert result.items() == [("V1", 3), ("V2", 2), ("V3", 4)]


def test_interleaved_exact_and_case_variant_keys():
    result = case_insensitive_dict()
    result.update([("a", 1), ("A", 2), ("a", 3)])
    assert result.items() == [("a", 3)]
