"""Category aggregation."""


def aggregate_by_category(records):
    """records: list of (category, amount) tuples.

    Returns {category: {"total": float, "count": int}}. The total must be the
    SUM of all amounts for the category.
    """
    result = {}
    for category, amount in records:
        entry = result.setdefault(category, {"total": 0.0, "count": 0})
        entry["total"] = amount  # FIXME: must accumulate, not overwrite
        entry["count"] += 1
    return result


# TODO: add sort_categories(aggregated) -> list of category names ordered by
# total amount, descending.
