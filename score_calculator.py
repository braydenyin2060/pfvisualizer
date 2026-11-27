import pandas as pd
import data_loader
import stkandttkcalculator as ttkcalc


WEIGHTS_BY_DISTANCE = {
    50:  {"ttk": 58,   "ttk_bounds": 6, "recoil": 1,    "handling": 15,   "uptime": 4,   "kills_per_mag": 4, "wall_pen": 10, "muzzle_velocity": 0,    "raw_damage": 2},
    100: {"ttk": 51,   "ttk_bounds": 5, "recoil": 7,    "handling": 12.5, "uptime": 5.5, "kills_per_mag": 4, "wall_pen": 10, "muzzle_velocity": 2.5,  "raw_damage": 2.5},
    150: {"ttk": 38.5, "ttk_bounds": 3, "recoil": 15,   "handling": 10,   "uptime": 10,  "kills_per_mag": 3, "wall_pen": 10, "muzzle_velocity": 7,    "raw_damage": 3.5},
    200: {"ttk": 26.5, "ttk_bounds": 2, "recoil": 22.5, "handling": 5,    "uptime": 15,  "kills_per_mag": 2, "wall_pen": 10, "muzzle_velocity": 13.5, "raw_damage": 3.5},
    250: {"ttk": 15,   "ttk_bounds": 2, "recoil": 30,   "handling": 2,    "uptime": 15,  "kills_per_mag": 1, "wall_pen": 10, "muzzle_velocity": 22,   "raw_damage": 3},
}

CATEGORY_ORDER = [
    "ttk",
    "ttk_bounds",
    "recoil",
    "handling",
    "uptime",
    "kills_per_mag",
    "wall_pen",
    "muzzle_velocity",
    "raw_damage",
]


def recoil_score(rating: float) -> float:
    """Convert a 0–10 recoil rating into a 0–100 score.

    7.5 maps to 75.0 pts (usable at all ranges, clearly not pinpoint),
    with diminishing gains at the top end so 9.5 -> 10.0 only adds 3.0 pts.
    """
    if not 0 <= rating <= 10:
        raise ValueError("Recoil rating must be between 0 and 10")

    if rating < 3.0:
        return rating * 8.0
    elif rating < 5.5:
        return 24.0 + (rating - 3.0) * 11.0
    elif rating < 7.5:
        return 51.5 + (rating - 5.5) * 11.75
    elif rating < 8.5:
        return 75.0 + (rating - 7.5) * 12.0
    elif rating < 9.0:
        return 87.0 + (rating - 8.5) * 11.0
    elif rating < 9.5:
        return 92.5 + (rating - 9.0) * 9.0
    else:
        return 97.0 + (rating - 9.5) * 6.0


def handling_score(rating: float) -> float:
    """Convert a 1–5 handling rating into a 0–100 score."""
    if not 1 <= rating <= 5:
        raise ValueError("Handling rating must be between 1 and 5")

    if rating < 2.0:
        return (rating - 1.0) * 20
    elif rating < 2.5:
        return 20 + (rating - 2.0) * 30
    elif rating < 3.0:
        return 35 + (rating - 2.5) * 30
    elif rating < 3.5:
        return 50 + (rating - 3.0) * 40
    else:
        return 70 + (rating - 3.5) * 20


def wall_pen_score(pen: float) -> float:
    """Convert wall penetration (studs) into a calibrated 0–100 score.

    Breakpoints:
    - <= 0.2 studs: 0.0   (cannot pierce thinnest 0.2-stud walls)
    - 0.5 studs:    30.0  (stark jump above 0.2 so low-pen guns clearly stand out)
    - 1.0 studs:    56.0  (normal 1.0-stud walls)
    - 1.1 studs:    64.0  (moderate, wider-feeling step across 1.0–1.1)
    - 1.2 studs:    82.0  (steepest surge: clears thickest 1.1-stud walls)
    - 1.3 studs:    89.0  (fast, decelerating climb into heavy pen)
    - 2.5+ studs:   100.0 (slow asymptotic taper to cap)
    """
    if pen < 0:
        raise ValueError("Wall penetration cannot be negative")
    elif pen <= 0.2:
        return 0.0
    elif pen < 0.5:
        return 30.0 * (pen - 0.2) / 0.3
    elif pen < 1.0:
        return 30.0 + 26.0 * (pen - 0.5) / 0.5
    elif pen < 1.1:
        return 56.0 + 8.0 * (pen - 1.0) / 0.1
    elif pen < 1.2:
        return 64.0 + 18.0 * (pen - 1.1) / 0.1
    elif pen < 1.3:
        return 82.0 + 7.0 * (pen - 1.2) / 0.1
    else:
        x = min(pen, 2.5)
        return 89.0 + 11.0 * ((x - 1.3) / 1.2) ** 0.7


def raw_damage_score(expected_damage: float) -> float:
    """Convert expected damage per hit into a 0–100 score."""
    if expected_damage < 0:
        raise ValueError("Expected damage cannot be negative")

    return min(100.0, expected_damage)


def muzzle_velocity_score(mv: float) -> float:
    """Convert muzzle velocity (studs/s) into a 0–100 score."""
    if mv < 0:
        raise ValueError("Muzzle velocity cannot be negative")
    elif mv < 700:
        return 10 * mv / 700
    elif mv < 1000:
        return 10 + 20 * (mv - 700) / 300
    elif mv < 1500:
        return 30 + 20 * (mv - 1000) / 500
    elif mv < 2000:
        return 50 + 15 * (mv - 1500) / 500
    elif mv < 2500:
        return 65 + 10 * (mv - 2000) / 500
    elif mv < 3000:
        return 75 + 15 * (mv - 2500) / 500
    elif mv < 3500:
        return 90 + 10 * (mv - 3000) / 500
    else:
        return 100.0


def calculate_uptime(
    mag_size: int,
    rpm: float,
    tactical_reload: float,
    empty_reload: float,
) -> float:
    """Calculate sustained-fire uptime as a fraction from 0 to 1."""
    if mag_size < 1:
        raise ValueError("Magazine size must be at least 1")
    if rpm <= 0:
        raise ValueError("RPM must be positive")
    if tactical_reload < 0 or empty_reload < 0:
        raise ValueError("Reload times cannot be negative")

    firing_time = (mag_size - 1) * 60 / rpm
    reload_time = 0.8 * tactical_reload + 0.2 * empty_reload
    cycle_time = firing_time + reload_time

    if cycle_time == 0:
        return 1.0

    return firing_time / cycle_time


def uptime_score(uptime: float) -> float:
    """Convert actual uptime (0–1) into a 0–100 score."""
    if not 0 <= uptime <= 1:
        raise ValueError("Uptime must be between 0 and 1")

    if uptime <= 0.20:
        return 0.0
    elif uptime < 0.35:
        return 30 * (uptime - 0.20) / 0.15
    elif uptime < 0.45:
        return 30 + 30 * (uptime - 0.35) / 0.10
    elif uptime < 0.55:
        return 60 + 10 * (uptime - 0.45) / 0.10
    elif uptime < 0.65:
        return 70 + 20 * (uptime - 0.55) / 0.10
    elif uptime < 0.70:
        return 90 + 5 * (uptime - 0.65) / 0.05
    elif uptime < 0.80:
        return 95 + 5 * (uptime - 0.70) / 0.10
    else:
        return 100.0


def kills_per_mag(mag_size: int, e_stk: float, accuracy: float = 1.0) -> float:
    """Calculate expected kills per magazine from mag size and expected STK."""
    if mag_size <= 0:
        raise ValueError("Magazine size must be positive.")
    if e_stk <= 0:
        raise ValueError("Expected STK must be positive.")
    if not 0 < accuracy <= 1.0:
        raise ValueError("Accuracy must be in (0, 1].")

    return (mag_size * accuracy) / e_stk


def kills_per_mag_score(kpm: float) -> float:
    """Convert Kills Per Mag (landed-hit basis) into a 0–100 score.

    Calibrated around standard 30-round 3–4 STK ARs (~7.5–10 KPM -> 65–75 pts),
    with steep penalties below 4 KPM and diminishing returns above 15 KPM.
    """
    if kpm < 0:
        raise ValueError("Kills per mag cannot be negative.")

    if kpm <= 1.0:
        return 0.0
    elif kpm < 3.0:
        return (kpm - 1.0) * 15.0
    elif kpm < 6.0:
        return 30.0 + (kpm - 3.0) * (25.0 / 3.0)
    elif kpm < 8.0:
        return 55.0 + (kpm - 6.0) * 6.5
    elif kpm < 10.0:
        return 68.0 + (kpm - 8.0) * 4.0
    elif kpm < 15.0:
        return 76.0 + (kpm - 10.0) * 2.4
    else:
        x = min(kpm, 30.0)
        return 88.0 + 12.0 * ((x - 15.0) / 15.0) ** 0.7


def expected_damage_from_transitions(
    damage: float,
    profile: dict,
    transitions: dict = ttkcalc.DEFAULT_TRANSITIONS,
) -> float:
    """Expected damage per shot using the opening hit distribution aligned to `profile`."""
    if None not in transitions and "H" in transitions:
        opening_row = transitions
    else:
        opening_row = transitions[None]

    aligned = ttkcalc._align_row_probs(opening_row, set(profile.keys()))
    return sum(damage * profile[zone] * p for zone, p in aligned.items())


def ttk_to_points(ttk: float, cutoff: float = 0.60) -> float:
    """Convert TTK in seconds into a 0–100 score."""
    if ttk <= 0:
        return 100.0
    if ttk >= cutoff:
        return 0.0
    return 100.0 * (1.0 - (ttk / cutoff) ** 0.85)


def ttk_bounds_score(
    damage: float,
    profile: dict,
    rpm: float,
    best_weight: float = 0.50,
    cutoff: float = 0.60,
) -> float:
    """Score theoretical best_ttk ceiling and worst_ttk floor separately (0–100)."""
    if not 0 <= best_weight <= 1:
        raise ValueError("best_weight must be between 0 and 1")

    fast_pts = ttk_to_points(ttkcalc.best_ttk(damage, profile, rpm), cutoff=cutoff)
    slow_pts = ttk_to_points(ttkcalc.worst_ttk(damage, profile, rpm), cutoff=cutoff)
    return best_weight * fast_pts + (1.0 - best_weight) * slow_pts


def aggregate_score(
    category_scores: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Calculate a weighted average of category scores (0–100)."""
    if not weights:
        raise ValueError("At least one category weight is required")

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Weights cannot be negative")

    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("Total weight must be positive")

    missing = set(weights) - set(category_scores)
    if missing:
        raise ValueError(f"Missing category scores: {sorted(missing)}")

    for category in weights:
        if not 0 <= category_scores[category] <= 100:
            raise ValueError(f"{category} score must be between 0 and 100")

    return sum(
        category_scores[category] * weight
        for category, weight in weights.items()
    ) / total_weight


def weights_at_distance(distance: float, anchors: dict = WEIGHTS_BY_DISTANCE) -> dict:
    """
    Weights for one distance, blended linearly between the anchor distances
    defined in `anchors`. Closer than the first anchor or farther than the last,
    it uses that end's weights unchanged. Each anchor is normalized to sum to 1
    before blending.
    """
    if not anchors:
        raise ValueError("At least one distance anchor is required")
    points = sorted(anchors.items())
    categories = set(points[0][1])

    normalized = []
    for anchor_distance, weights in points:
        if set(weights) != categories:
            raise ValueError(f"Anchor {anchor_distance} has different categories than the first anchor")
        if any(w < 0 for w in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError(f"Anchor {anchor_distance} needs non-negative weights with a positive total")
        total = sum(weights.values())
        normalized.append((anchor_distance, {k: w / total for k, w in weights.items()}))

    if distance <= normalized[0][0]:
        return dict(normalized[0][1])
    if distance >= normalized[-1][0]:
        return dict(normalized[-1][1])
    for (d0, w0), (d1, w1) in zip(normalized, normalized[1:]):
        if d0 <= distance <= d1:
            t = (distance - d0) / (d1 - d0)
            return {k: w0[k] * (1 - t) + w1[k] * t for k in w0}


def build_gun(data: dict, gun_id, distance: float, fire_mode_idx: int = 0) -> dict:
    """Build the standardized gun dict at `distance` using data_loader getters."""
    info = data_loader.get_gun_info(data, gun_id)

    if info["damage_ranges"].empty:
        raise ValueError(f"No damage ranges found for gun_id {gun_id}")
    if info["multis"] is None:
        raise ValueError(f"No multipliers found for gun_id {gun_id}")
    if info["fire_modes"].empty:
        raise ValueError(f"No fire modes found for gun_id {gun_id}")
    if info["ratings"] is None:
        raise ValueError(f"No ratings found for gun_id {gun_id}")
    if info["stats"] is None:
        raise ValueError(f"No stats found for gun_id {gun_id}")

    fire_mode_row = info["fire_modes"].iloc[fire_mode_idx]
    rpm_col = "start_rpm" if "start_rpm" in fire_mode_row.index else "rpm"

    ratings = info["ratings"]
    stats = info["stats"]

    required_fields = {
        "recoil_rating": ratings.get("recoil_rating"),
        "handling_rating": ratings.get("handling_rating"),
        "ammo_capacity": stats.get("ammo_capacity"),
        "tactical_reload": stats.get("tactical_reload"),
        "empty_reload": stats.get("empty_reload"),
        "wall_pen": stats.get("wall_pen"),
        "muzzle_velocity": stats.get("muzzle_velocity"),
    }
    missing = [k for k, v in required_fields.items() if pd.isna(v)]
    if missing:
        raise ValueError(f"gun_id '{gun_id}' has blank/NaN fields: {missing}")

    return {
        "gun_id": info["gun_id"],
        "gun_name": info["gun"]["gun_name"],
        "damage": ttkcalc.damage_at_range(info["damage_ranges"], distance),
        "damage_profile": ttkcalc.hit_profile(info["multis"]),
        "rpm": float(fire_mode_row[rpm_col]),
        "recoil_rating": float(ratings["recoil_rating"]),
        "handling_rating": float(ratings["handling_rating"]),
        "mag_size": int(stats["ammo_capacity"]),
        "tactical_reload": float(stats["tactical_reload"]),
        "empty_reload": float(stats["empty_reload"]),
        "wall_pen": float(stats["wall_pen"]),
        "muzzle_velocity": float(stats["muzzle_velocity"]),
    }


def score_weapon(
    gun: dict,
    weights: dict[str, float],
    transitions: dict = ttkcalc.DEFAULT_TRANSITIONS,
) -> dict:
    """Calculate all category scores and the overall weapon score."""
    stk_probs = ttkcalc.calculate_stk_probabilities(
        gun["damage"],
        gun["damage_profile"],
        transitions=transitions,
    )
    e_stk = ttkcalc.expected_stk(stk_probs)
    e_ttk = ttkcalc.expected_ttk(stk_probs, gun["rpm"])

    ttk = ttk_to_points(e_ttk)
    bounds = ttk_bounds_score(gun["damage"], gun["damage_profile"], gun["rpm"])

    recoil = recoil_score(gun["recoil_rating"])
    handling = handling_score(gun["handling_rating"])

    uptime = uptime_score(
        calculate_uptime(
            gun["mag_size"],
            gun["rpm"],
            gun["tactical_reload"],
            gun["empty_reload"],
        )
    )
    kpm = kills_per_mag_score(kills_per_mag(gun["mag_size"], e_stk))

    wall_pen = wall_pen_score(gun["wall_pen"])
    muzzle_velocity = muzzle_velocity_score(gun["muzzle_velocity"])

    expected_dmg = expected_damage_from_transitions(
        gun["damage"],
        gun["damage_profile"],
        transitions=transitions,
    )
    raw_damage = raw_damage_score(expected_dmg)

    categories = {
        "ttk": ttk,
        "ttk_bounds": bounds,
        "recoil": recoil,
        "handling": handling,
        "uptime": uptime,
        "kills_per_mag": kpm,
        "wall_pen": wall_pen,
        "muzzle_velocity": muzzle_velocity,
        "raw_damage": raw_damage,
    }

    return {
        "score": aggregate_score(categories, weights),
        "categories": categories,
    }


if __name__ == "__main__":
    data = data_loader.load_all("data")
    TEST_DISTANCES = [0, 50, 100, 150, 200, 250]

    # =========================================================================
    # SECTION 1: Detailed Category Breakdown (Single/Few Guns)
    # =========================================================================
    RUN_DETAILED = False
    DETAILED_GUN_IDS = ["ak12"]

    if RUN_DETAILED and DETAILED_GUN_IDS:
        for gid in DETAILED_GUN_IDS:
            try:
                print("=" * 80)
                for dist in TEST_DISTANCES:
                    gun = build_gun(data, gid, dist)
                    weights = weights_at_distance(dist, WEIGHTS_BY_DISTANCE)
                    result = score_weapon(gun, weights)

                    if dist == TEST_DISTANCES[0]:
                        print(f"{gun['gun_name']} (gun_id: {gid}, {gun['rpm']:.0f} RPM, {gun['mag_size']} rnds)")
                        print("-" * 80)

                    cat_str = " | ".join(
                        f"{cat}: {result['categories'][cat]:5.1f}"
                        for cat in CATEGORY_ORDER
                    )
                    print(f"@ {dist:>3} studs -> TOTAL: {result['score']:5.2f}  ||  {cat_str}")
                print()
            except ValueError as e:
                print(f"Skipping '{gid}': {e}\n")

    # =========================================================================
    # SECTION 2: Compact Score-Only Table (Bulk Comparison / All ARs)
    # =========================================================================
    RUN_COMPACT = True
    COMPACT_GUN_IDS = [
        "ak12", "bren2", "an94", "as_val", "scarl", "aug_a1", "m16a4", "g36", "m16a1",
        "m16a3", "type_20", "aug_a2", "k2", "famas_g2", "ak47", "l85a2",
        "hk416", "ak74", "famas_f1", "qbz95", "akm", "qbz97a", "ak103", "tar21", "type_88", "m231", "c7a2",
        "ak12m", "mac15", "stg44", "ia2_ar", "bren3", "l85a3", "ak15", "spear_lt", "vhsd2", "ak19", "m38a7", "aek971", "colt_acr", "g11k2",
    ]  # Replace/adjust to match your exact gun_ids in data

    if RUN_COMPACT and COMPACT_GUN_IDS:
        dist_headers = " | ".join(f"{d:>4}s" for d in TEST_DISTANCES)
        header = f"{'Weapon':<18} | {'ID':<10} | {dist_headers} | {'Avg':>5}"
        print("=" * len(header))
        print(header)
        print("-" * len(header))

        for gid in COMPACT_GUN_IDS:
            try:
                scores = []
                gun_name = ""
                for dist in TEST_DISTANCES:
                    gun = build_gun(data, gid, dist)
                    gun_name = gun["gun_name"]
                    weights = weights_at_distance(dist, WEIGHTS_BY_DISTANCE)
                    scores.append(score_weapon(gun, weights)["score"])

                avg_score = sum(scores) / len(scores)
                score_cols = " | ".join(f"{s:5.1f}" for s in scores)
                print(f"{gun_name:<18} | {gid:<10} | {score_cols} | {avg_score:5.1f}")
            except ValueError as e:
                print(f"{'SKIPPED':<18} | {gid:<10} | {e}")

        print("=" * len(header))