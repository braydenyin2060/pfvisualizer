"""
Phantom Forces STK (Shots-To-Kill) & TTK Calculator

Pure-math calculation engine: never reads files directly, taking DataFrames or
raw numbers as arguments. Computes damage falloff, Markov-dependent STK
probabilities, expected STK/TTK, theoretical bounds, and requirement labels.
"""

import math
import pandas as pd

DEFAULT_MAX_HEALTH = 100
_EPS = 1e-9  # Guards floating-point precision at lethal thresholds

# Flattened Markov transition matrix for automatic weapons (conditioned on landed hits).
# Key = last hit zone (None for opening shot), Value = next-shot hit probabilities.
DEFAULT_TRANSITIONS = {
    None: {"H": 0.125, "T": 0.535, "L": 0.34},  # Opening shot (Shot 1)
    "H":  {"H": 0.35, "T": 0.48, "L": 0.17},  # Follow-up after Headshot
    "T":  {"H": 0.115, "T": 0.545, "L": 0.340},  # Follow-up after Torso hit
    "L":  {"H": 0.068, "T": 0.492, "L": 0.44},  # Follow-up after Limb hit
}


def damage_at_range(damage_ranges: pd.DataFrame, distance: float) -> float:
    """
    Base (unmultiplied) damage for a gun at a given distance using its
    sorted falloff segments (from data_loader.get_damage_ranges).
    """
    if damage_ranges.empty:
        raise ValueError("No damage ranges provided.")

    first = damage_ranges.iloc[0]
    if distance <= first["range_start"]:
        return float(first["damage_start"])

    previous_end_damage = float(first["damage_start"])
    for seg in damage_ranges.itertuples():
        start, end = seg.range_start, seg.range_end
        if distance < start:
            return previous_end_damage
        if pd.isna(end) or math.isinf(end):
            return float(seg.damage_start)
        if distance < end:
            if end == start:
                return float(seg.damage_start)
            t = (distance - start) / (end - start)
            return float(seg.damage_start + t * (seg.damage_end - seg.damage_start))
        previous_end_damage = float(seg.damage_end)
    return previous_end_damage


def hit_profile(multis: dict) -> dict:
    """
    Maps hit-location label -> damage multiplier using the dict returned
    by data_loader.get_multis (e.g. {"head_multi": 1.4, "torso_multi": 1.0}).

    Always includes "H" (headshot) and "L" (limbshot, 1.0x baseline).
    Includes "T" (torso) only when torso_multi is distinct from 1.0.
    """
    if multis is None:
        raise ValueError("Multipliers dict is None.")

    profile = {"H": float(multis["head_multi"]), "L": 1.0}
    torso_multi = multis.get("torso_multi")
    if pd.notna(torso_multi) and not math.isclose(float(torso_multi), 1.0):
        profile["T"] = float(torso_multi)
    return profile


def lowest_stk(damage_ranges: pd.DataFrame, multis: dict,
               max_health: int = DEFAULT_MAX_HEALTH) -> int:
    """
    Lowest theoretical STK across all ranges assuming maximum base damage
    and all headshots.
    """
    if damage_ranges.empty:
        raise ValueError("No damage ranges provided.")
    best_damage = max(damage_ranges["damage_start"].max(), damage_ranges["damage_end"].max())
    head_multi = hit_profile(multis)["H"]
    return math.ceil(max_health / (best_damage * head_multi))


def stk_at_range(damage: float, profile: dict, max_health: int = DEFAULT_MAX_HEALTH) -> dict:
    """
    All-homogeneous STK per hit location at a given base damage.
    e.g. {"H": 3, "T": 4, "L": 4}
    """
    return {
        label: math.ceil(max_health / (damage * multi))
        for label, multi in profile.items()
    }


def _align_row_probs(row_probs: dict, active_zones: set) -> dict:
    """
    Aligns a transition row with the weapon's active hit zones.
    If 'T' is absent from `active_zones` (torso_multi == 1.0), folds 'T'
    probability mass into 'L' and normalizes so active probabilities sum to 1.0.
    """
    aligned = {}
    t_mass = 0.0 if "T" in active_zones else row_probs.get("T", 0.0)

    for zone in active_zones:
        p = row_probs.get(zone, 0.0)
        if zone == "L":
            p += t_mass
        aligned[zone] = p

    total = sum(aligned.values())
    if total <= 0:
        raise ValueError("Aligned hit probabilities sum to 0.")
    return {z: p / total for z, p in aligned.items()}


def calculate_stk_probabilities(
    damage: float,
    profile: dict,
    transitions: dict = DEFAULT_TRANSITIONS,
    max_health: int = DEFAULT_MAX_HEALTH,
    max_shots: int = 25,
) -> dict:
    """
    Computes exact P(nSK) using a Dynamic Programming Markov chain over
    (remaining_hp, last_hit_zone) states.

    - `transitions`: dict mapping `last_hit` (None, 'H', 'T', 'L') to next-shot
      probabilities. Also accepts a flat dict {'H': ..., 'T': ..., 'L': ...}
      if you ever want to pass an I.I.D. distribution.
    """
    if damage <= 0:
        raise ValueError("Damage must be positive.")

    # Support passing a flat I.I.D. probability dict as a fallback
    if None not in transitions and "H" in transitions:
        transitions = {None: transitions}

    dmgs = {zone: damage * multi for zone, multi in profile.items()}
    active_zones = set(dmgs.keys())

    # Pre-align every row in the transition matrix to the weapon's active zones
    aligned_transitions = {
        state: _align_row_probs(row, active_zones)
        for state, row in transitions.items()
    }

    # State: (remaining_hp, last_hit_zone) -> probability mass
    current_state = {(float(max_health), None): 1.0}
    stk_probs = {}

    shot = 0
    while current_state and shot < max_shots:
        shot += 1
        next_state = {}
        kill_prob = 0.0

        for (rem_hp, last_hit), state_prob in current_state.items():
            row_probs = aligned_transitions.get(last_hit, aligned_transitions[None])

            for zone, p_hit in row_probs.items():
                if p_hit <= 0:
                    continue

                new_hp = rem_hp - dmgs[zone]
                branch_prob = state_prob * p_hit

                if new_hp <= _EPS:
                    kill_prob += branch_prob
                else:
                    rounded_hp = round(new_hp, 2)
                    key = (rounded_hp, zone)
                    next_state[key] = next_state.get(key, 0.0) + branch_prob

        if kill_prob > 0:
            stk_probs[shot] = kill_prob

        current_state = next_state

    return stk_probs


def expected_stk(stk_probs: dict) -> float:
    """Expected shots-to-kill E[STK] from {n_shots: probability}."""
    return sum(n * p for n, p in stk_probs.items())


def expected_ttk(stk_probs: dict, rpm: float) -> float:
    """Expected time-to-kill E[TTK] in seconds from {n_shots: probability}."""
    return sum(ttk_seconds(n, rpm) * p for n, p in stk_probs.items())


def get_stk_requirement(n_shots: int, damage: float, profile: dict,
                        max_health: int = DEFAULT_MAX_HEALTH) -> str:
    """
    Dynamically generates human-readable hit requirements for an N-shot kill.
    Handles standard headshots, torso buffs, and torso-penalized (< 1.0x) weapons.
    """
    d_head = damage * profile.get("H", 1.0)
    d_torso = damage * profile.get("T", 1.0)
    d_limb = damage * profile.get("L", 1.0)

    # Case 1: Body shots alone cannot kill; headshots are mandatory
    d_body_max = max(d_limb, d_torso)
    if n_shots * d_body_max < max_health - _EPS:
        if d_head > d_body_max:
            min_h = math.ceil((max_health - n_shots * d_body_max - _EPS) / (d_head - d_body_max))
            min_h = max(1, min_h)
            if min_h == n_shots:
                return f"All {n_shots} Headshot{'s' if n_shots > 1 else ''}"
            return f"At least {min_h} Headshot{'s' if min_h > 1 else ''} (+ {n_shots - min_h} Body)"
        return "Headshots Required"

    # Case 2: Body shots alone can kill
    # Subcase 2A: Torso has a penalty (d_torso < d_limb)
    if "T" in profile and d_torso < d_limb - _EPS:
        if n_shots * d_torso >= max_health - _EPS:
            return "All Torso / Any Body (Worst Case)"

        min_l = math.ceil((max_health - n_shots * d_torso - _EPS) / (d_limb - d_torso))
        max_t = n_shots - min_l
        if min_l == n_shots:
            return f"All {n_shots} Limbs (0 Torso)"
        return f"At least {min_l} Limbs (Max {max_t} Torso)"

    # Subcase 2B: Torso is buffed or equal to limb
    if n_shots * d_limb >= max_health - _EPS:
        return "All Torso / Limbs"

    if "T" in profile and d_torso > d_limb + _EPS:
        min_t = math.ceil((max_health - n_shots * d_limb - _EPS) / (d_torso - d_limb))
        if min_t == n_shots:
            return f"All {n_shots} Torso hits (0 Limbs)"
        return f"At least {min_t} Torso hit{'s' if min_t > 1 else ''} (+ {n_shots - min_t} Limbs)"

    return "Mixed Hits"


def shot_combinations(damage: float, profile: dict, max_health: int = DEFAULT_MAX_HEALTH) -> dict:
    """
    Reference/debug tree search: returns all exact ordered shot sequences
    that achieve an elimination on precisely shot N.
    """
    labels = sorted(profile, key=lambda label: -profile[label])
    dmgs = {label: damage * profile[label] for label in labels}

    min_n = math.ceil(max_health / max(dmgs.values()))
    max_n = math.ceil(max_health / min(dmgs.values()))

    combos = {n: [] for n in range(min_n, max_n + 1)}

    def build_paths(current_path: tuple, current_dmg: float):
        for label in labels:
            new_dmg = current_dmg + dmgs[label]
            new_path = current_path + (label,)

            if new_dmg >= max_health - _EPS:
                combos[len(new_path)].append(new_path)
            elif len(new_path) < max_n:
                build_paths(new_path, new_dmg)

    build_paths((), 0.0)
    return {n: seqs for n, seqs in combos.items() if seqs}


def stk_range_shotsonly(damage: float, profile: dict, max_health: int = DEFAULT_MAX_HEALTH) -> list:
    """All achievable STK counts at a specific distance (e.g. [2, 3, 4])."""
    dmgs = [damage * multi for multi in profile.values()]
    min_n = math.ceil(max_health / max(dmgs))
    max_n = math.ceil(max_health / min(dmgs))
    return list(range(min_n, max_n + 1))


def ttk_seconds(num_shots: int, rpm: float) -> float:
    """Time in seconds to fire num_shots. First shot is instant (0 sec)."""
    if num_shots <= 1:
        return 0.0
    return (num_shots - 1) * (60.0 / rpm)


def best_ttk(damage: float, profile: dict, rpm: float, max_health: int = DEFAULT_MAX_HEALTH) -> float:
    """Fastest achievable TTK at this damage."""
    min_shots = min(stk_range_shotsonly(damage, profile, max_health))
    return ttk_seconds(min_shots, rpm)


def worst_ttk(damage: float, profile: dict, rpm: float, max_health: int = DEFAULT_MAX_HEALTH) -> float:
    """Slowest achievable TTK at this damage."""
    max_shots = max(stk_range_shotsonly(damage, profile, max_health))
    return ttk_seconds(max_shots, rpm)


def stk_ttk_at_range(data: dict, gun_id, distance: float, fire_mode: str = None,
                     max_health: int = DEFAULT_MAX_HEALTH) -> list:
    """
    [(shots, ttk_seconds), ...] for every achievable STK count at this distance.
    """
    import data_loader

    damage_ranges = data_loader.get_damage_ranges(data, gun_id)
    multis = data_loader.get_multis(data, gun_id)
    fire_modes = data_loader.get_fire_modes(data, gun_id)

    if fire_mode is not None:
        fire_modes = fire_modes[fire_modes["fire_mode"].str.lower() == fire_mode.lower()]
    rpm = float(fire_modes.iloc[0]["start_rpm"])

    dmg = damage_at_range(damage_ranges, distance)
    profile = hit_profile(multis)

    return [(n, ttk_seconds(n, rpm)) for n in stk_range_shotsonly(dmg, profile, max_health)]


def format_combinations(combos: dict, rpm: float = None) -> str:
    """Pretty-prints shot combinations grouped by STK, optionally with TTK."""
    lines = []
    for n in sorted(combos):
        combo_strs = ", ".join(" ".join(combo) for combo in combos[n])
        if rpm is not None:
            ttk = ttk_seconds(n, rpm)
            lines.append(f"{n}SK ({ttk:.3f} sec): {combo_strs}")
        else:
            lines.append(f"{n}SK: {combo_strs}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Active Markov transition matrix (swap out to test sharper/flatter aim profiles)
    ACTIVE_TRANSITIONS = DEFAULT_TRANSITIONS

    def print_distance_report(dist_label: str, dmg: float, profile: dict, rpm: float):
        probs = calculate_stk_probabilities(dmg, profile, ACTIVE_TRANSITIONS)
        e_stk = expected_stk(probs)
        e_ttk = expected_ttk(probs, rpm)

        print(f"\nDistance: {dist_label} | Base Damage: {dmg:.2f}")
        print(
            f"  Theoretical Bounds: Best TTK = {best_ttk(dmg, profile, rpm):.3f}s "
            f"| Worst TTK = {worst_ttk(dmg, profile, rpm):.3f}s"
        )
        print(f"  Expected Metrics:   eSTK = {e_stk:.2f} shots | eTTK = {e_ttk:.3f}s")
        print("  STK Breakdown:")

        for n_shots, p in sorted(probs.items()):
            ttk = ttk_seconds(n_shots, rpm)
            req = get_stk_requirement(n_shots, dmg, profile)
            print(f"    - {n_shots}SK ({ttk:.3f}s): {p * 100:5.1f}% | {req}")

    # =========================================================================
    # SECTION 1: Database Weapons (Loaded via data_loader)
    # =========================================================================
    RUN_DB_WEAPONS = True
    GUN_IDS = ["hk416","vhsd2"]
    SAMPLE_DISTANCES = [0, 50, 100, 150]

    if RUN_DB_WEAPONS and GUN_IDS:
        import data_loader

        data = data_loader.load_all("data")

        for gid in GUN_IDS:
            gun_info = data_loader.get_gun_info(data, gid)
            gun_name = gun_info["gun"]["gun_name"]
            ranges = gun_info["damage_ranges"]
            profile = hit_profile(gun_info["multis"])
            rpm = float(gun_info["fire_modes"].iloc[0]["start_rpm"])

            print("=" * 70)
            print(f"{gun_name} (gun_id: {gid}, {rpm:.0f} RPM)")
            print(f"Profile Multipliers: {profile}")
            print(f"Lowest Theoretical STK: {lowest_stk(ranges, gun_info['multis'])}")
            print("=" * 70)

            for dist in SAMPLE_DISTANCES:
                dmg = damage_at_range(ranges, dist)
                print_distance_report(f"{dist:>3} studs", dmg, profile, rpm)

    # =========================================================================
    # SECTION 2: Custom Sandbox Weapons (Plug in your own numbers)
    # =========================================================================
    RUN_CUSTOM_WEAPONS = False
    CUSTOM_WEAPONS = [
        {
            "name": "Gun A (31 -> 43 Head, No 2SK)",
            "rpm": 700,
            "head_multi": 43.0 / 31.0,
            "torso_multi": 1.0,
            "damages": {
                "Close (0 studs)": 31.0,
            },
        },
        {
            "name": "Gun B (32 -> 50 Head, HH 2SK)",
            "rpm": 700,
            "head_multi": 50.0 / 32.0,
            "torso_multi": 1.0,
            "damages": {
                "Close (0 studs)": 32.0,
            },
        },
    ]

    if RUN_CUSTOM_WEAPONS and CUSTOM_WEAPONS:
        for weapon in CUSTOM_WEAPONS:
            raw_multis = {
                "head_multi": weapon["head_multi"],
                "torso_multi": weapon.get("torso_multi", 1.0),
            }
            profile = hit_profile(raw_multis)
            rpm = float(weapon["rpm"])
            max_dmg = max(weapon["damages"].values())
            min_possible_stk = math.ceil(DEFAULT_MAX_HEALTH / (max_dmg * profile["H"]))

            print("\n" + "=" * 70)
            print(f"[CUSTOM] {weapon['name']} ({rpm:.0f} RPM)")
            print(f"Profile Multipliers: {profile}")
            print(f"Lowest Theoretical STK: {min_possible_stk}")
            print("=" * 70)

            for label, dmg in weapon["damages"].items():
                print_distance_report(label, float(dmg), profile, rpm)