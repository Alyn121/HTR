from scripts.combine_v5_fallback import select_available


def test_cascade_prefers_primary_success_without_reading_reference_quality():
    primary = {"prediction": "a", "ground_truth": "b", "error": None}
    fallback = {"prediction": "b", "error": None}
    assert select_available(primary, fallback) == (primary, "primary_31")


def test_cascade_uses_fallback_only_for_unavailable_primary():
    fallback = {"prediction": "a", "error": None}
    assert select_available({"error": "HTTP_429"}, fallback) == (fallback, "fallback_35")
    assert select_available(None, fallback) == (fallback, "fallback_35")
    assert select_available(None, {"error": "HTTP_429"}) == (None, "no_successful_source")
