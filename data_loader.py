import pandas as pd
import difflib

def load_guns(path="gun_names.csv"):
    return pd.read_csv(path)

def load_fire_modes(path="fire_modes.csv"):
    return pd.read_csv(path)

def load_damage_ranges(path="damage_ranges.csv"):
    return pd.read_csv(path).sort_values(["gun_id", "range_start"])

def load_projectile_profiles(path="projectile_profiles.csv"):
    return pd.read_csv(path)

def load_damage_multis(path="damage_multis.csv"):
    return pd.read_csv(path)

def load_gun_ratings(path="gun_ratings.csv"):
    return pd.read_csv(path)

def load_gun_stats(path="gun_stats.csv"):
    return pd.read_csv(path)

def load_all(folder="."):
    return {
        "gun_names": load_guns(f"{folder}/gun_names.csv"),
        "fire_modes": load_fire_modes(f"{folder}/fire_modes.csv"),
        "damage_ranges": load_damage_ranges(f"{folder}/damage_ranges.csv"),
        "projectile_profiles": load_projectile_profiles(f"{folder}/projectile_profiles.csv"),
        "damage_multis": load_damage_multis(f"{folder}/damage_multis.csv"),
        "gun_ratings": load_gun_ratings(f"{folder}/gun_ratings.csv"),
        "gun_stats": load_gun_stats(f"{folder}/gun_stats.csv"),
    }

"""
Look-up helpers: pull everything about a gun by its ID reference from the
dict that load_all() returns, so you never have to filter DataFrames by hand.

In the guns table (gun_names.csv), gun_id is the ID reference (e.g. "vhsd2")
that every table joins on, and gun_name is just the display name
(e.g. "VHS-D2"). Look guns up by ID.

Paste this into data_loader.py (and delete the duplicate imports), or keep it
as its own file. It deliberately imports none of the calculator modules, so
data flows loader -> main -> calculators and nothing imports in a circle.

    data = load_all("data")
    info = get_gun_info(data, "hk416")
    info["damage_ranges"]     # DataFrame, sorted by range_start
    info["multis"]            # {"head_multi": 1.5, "torso_multi": 1.0}
    describe_gun(data, "vhsd2")    # quick readable printout
"""

# Which key of load_all()'s dict holds each table. Change to match your loader.
TABLE_KEYS = {
    "gun_names": "gun_names",
    "damage_ranges": "damage_ranges",
    "damage_multis": "damage_multis",
    "fire_modes": "fire_modes",
    "gun_ratings": "gun_ratings",
    "gun_stats": "gun_stats",
    "projectile_profiles": "projectile_profiles",
}


# ------------------------------------------------------------------ internals
def _table(data: dict, name: str, required: bool = True):
    key = TABLE_KEYS[name]
    if key not in data:
        if required:
            raise KeyError(f"data has no '{key}' table (needed for '{name}'). "
                           f"Keys present: {list(data.keys())}. Fix TABLE_KEYS.")
        return None
    return data[key]


def _single_row(data: dict, table_name: str, gun_id):
    """The gun's one row in a table as a dict (without gun_id), or None if it has none."""
    table = _table(data, table_name)
    rows = table[table["gun_id"] == gun_id]
    if rows.empty:
        return None
    return rows.iloc[0].drop("gun_id").to_dict()


# ----------------------------------------------------------------- find a gun
def find_gun(data: dict, gun) -> pd.Series:
    """
    The gun's row from the guns table. `gun` is its ID reference (the gun_id
    column, e.g. "vhsd2") or a row you already have. The display name
    (gun_name, e.g. "VHS-D2") is for showing, not for looking up.
    """
    if isinstance(gun, pd.Series):
        return gun
    guns = _table(data, "gun_names")
    rows = guns[guns["gun_id"] == gun]
    if rows.empty:
        names = dict(zip(guns["gun_id"], guns["gun_name"]))
        candidates = {}
        for gun_id, name in names.items():
            candidates[str(gun_id).lower()] = gun_id
            candidates[str(name).lower()] = gun_id
        close_ids = []
        for match in difflib.get_close_matches(str(gun).lower(), list(candidates), n=3, cutoff=0.6):
            if candidates[match] not in close_ids:
                close_ids.append(candidates[match])
        hint = ""
        if close_ids:
            hint = " Did you mean: " + ", ".join(f"'{i}' ({names[i]})" for i in close_ids) + "?"
        raise ValueError(f"No gun with id '{gun}'.{hint}")
    return rows.iloc[0]


def list_guns(data: dict, category: str = None) -> list:
    """[(gun_id, display name), ...] sorted by id, optionally one category (ignoring case and spaces)."""
    guns = _table(data, "gun_names")
    if category is not None:
        guns = guns[guns["category"].astype(str).str.strip().str.lower() == category.strip().lower()]
    return sorted(zip(guns["gun_id"], guns["gun_name"]))


# ------------------------------------------------------------------- getters
# Each takes the data dict and a gun (name, gun_id, or row).
def get_damage_ranges(data: dict, gun) -> pd.DataFrame:
    """All falloff segments for the gun, sorted by range_start (empty if none)."""
    gun_id = find_gun(data, gun)["gun_id"]
    table = _table(data, "damage_ranges")
    return table[table["gun_id"] == gun_id].sort_values("range_start").reset_index(drop=True)


def get_multis(data: dict, gun) -> dict:
    """{"head_multi": ..., "torso_multi": ...} (or None if the gun has no row)."""
    return _single_row(data, "damage_multis", find_gun(data, gun)["gun_id"])


def get_fire_modes(data: dict, gun) -> pd.DataFrame:
    """Every fire mode row for the gun (empty if none)."""
    gun_id = find_gun(data, gun)["gun_id"]
    table = _table(data, "fire_modes")
    return table[table["gun_id"] == gun_id].reset_index(drop=True)


def get_ratings(data: dict, gun) -> dict:
    """{"recoil_rating": ..., "handling_rating": ...} (or None)."""
    return _single_row(data, "gun_ratings", find_gun(data, gun)["gun_id"])


def get_stats(data: dict, gun) -> dict:
    """wall_pen, muzzle_velocity, reloads, ammo (or None)."""
    return _single_row(data, "gun_stats", find_gun(data, gun)["gun_id"])


def get_projectile_profiles(data: dict, gun):
    """
    The gun's projectile profile row(s) as a DataFrame, or None while profiles
    aren't linked to guns yet. Looks for a projectile_profile_id column on the
    guns table and on the gun's fire_modes rows, so it starts working as soon
    as you add that link to either.
    """
    profiles = _table(data, "projectile_profiles", required=False)
    if profiles is None or "projectile_profile_id" not in profiles.columns:
        return None
    gun_row = find_gun(data, gun)

    ids = set()
    if "projectile_profile_id" in gun_row.index and pd.notna(gun_row["projectile_profile_id"]):
        ids.add(gun_row["projectile_profile_id"])
    fire_modes = get_fire_modes(data, gun_row)
    if "projectile_profile_id" in fire_modes.columns:
        ids.update(fire_modes["projectile_profile_id"].dropna().unique())

    if not ids:
        return None
    return profiles[profiles["projectile_profile_id"].isin(ids)].reset_index(drop=True)


def get_gun_info(data: dict, gun) -> dict:
    """Everything about one gun in a single dict."""
    gun_row = find_gun(data, gun)
    return {
        "gun_id": gun_row["gun_id"],
        "gun": gun_row,
        "damage_ranges": get_damage_ranges(data, gun_row),
        "multis": get_multis(data, gun_row),
        "fire_modes": get_fire_modes(data, gun_row),
        "ratings": get_ratings(data, gun_row),
        "stats": get_stats(data, gun_row),
        "projectile_profiles": get_projectile_profiles(data, gun_row),
    }


# --------------------------------------------------------------- quick print
def describe_gun(data: dict, gun) -> None:
    """Prints a readable summary of everything known about the gun."""
    info = get_gun_info(data, gun)
    row = info["gun"]
    extras = ", ".join(f"{col}: {row[col]}" for col in row.index if col not in ("gun_id", "gun_name"))
    print(f"{row['gun_name']} (gun_id {info['gun_id']})  {extras}")

    def table(title, frame):
        print(f"\n{title}")
        if frame is None:
            print("  (not linked yet)")
        elif frame.empty:
            print("  (none)")
        else:
            print(frame.drop(columns=["gun_id"], errors="ignore").to_string(index=False))

    def pairs(title, mapping):
        print(f"\n{title}")
        print("  (none)" if mapping is None else "  " + ", ".join(f"{k}={v}" for k, v in mapping.items()))

    table("Damage ranges", info["damage_ranges"])
    pairs("Multipliers", info["multis"])
    table("Fire modes", info["fire_modes"])
    pairs("Ratings", info["ratings"])
    pairs("Stats", info["stats"])
    table("Projectile profiles", info["projectile_profiles"])