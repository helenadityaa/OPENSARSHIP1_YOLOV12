CLASS_NAMES = ["Bulk Carrier", "Container Ship", "Fishing", "Tanker"]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {i: name for i, name in enumerate(CLASS_NAMES)}


def normalize_text(value):
    return str(value).strip().lower()


def map_ship_class(row):
    category = normalize_text(row.get("category", ""))
    elaborated = normalize_text(row.get("Elaborated_type", ""))

    if category == "cargo":
        if "bulk carrier" in elaborated or elaborated == "bulker":
            return CLASS_TO_ID["Bulk Carrier"]
        if "container ship" in elaborated or "containership" in elaborated:
            return CLASS_TO_ID["Container Ship"]

    if category == "fishing":
        return CLASS_TO_ID["Fishing"]

    if category == "tanker":
        return CLASS_TO_ID["Tanker"]

    return None
