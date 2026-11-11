"""
Phantom Forces STK (Shots-To-Kill) and TTK Calculator

This module is pure math: it never reads files directly, taking tables, dicts,
or raw numbers as arguments. Integrates with data_loader.py getters using gun_id.
"""

import math
import pandas as pd

DEFAULT_MAX_HEALTH = 100
_EPS = 1e-9  # Guards float precision when damage lands exactly on threshold


# =====================================================================
# Core Falloff & Profile Lookups
# =====================================================================

def damage_at_range(damage_ranges: pd.DataFrame, distance: float) -> float:
    """
    Base (unmultiplied) damage for a gun at a given distance using its
    sorted falloff segments (from data_loader.get_damage_ranges).

    - Before the first segment starts: damage_start of the first segment.
    - Inside a segment: linear interpolation between damage_start and damage_end.
    - In a gap between segments: damage_end of the previous segment.
    - Past the last segment: damage_end of the last segment.
    - Infinite or NaN range_end treated as flat at damage_start.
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

# =====================================================================
# Dynamic Programming STK Probabilities & Requirements
# =====================================================================

def calculate_stk_probabilities(damage: float, profile: dict, hit_probs: dict,
                                max_health: int = DEFAULT_MAX_HEALTH) -> dict:
    """
    Computes exact P(nSK) using dynamic programming / Markov state transitions
    over remaining health. Runs in O(shots * unique_hp_states) <= 0.5ms.

    hit_probs: e.g. {'H': 0.10, 'T': 0.56, 'L': 0.34}
    profile:   e.g. {'H': 1.4, 'T': 1.0, 'L': 1.0}
    returns:   {shot_count: probability, ...}
    """
    dmgs = {label: damage * profile[label] for label in profile if label in hit_probs}

    # Normalize hit probabilities across active profile keys
    active_probs = {label: hit_probs.get(label, 0.0) for label in dmgs}
    total_active_p = sum(active_probs.values())
    if total_active_p <= 0:
        raise ValueError("Hit probabilities for active damage zones must sum to > 0.")
    norm_probs = {k: v / total_active_p for k, v in active_probs.items()}

    # State: remaining_hp -> probability mass
    current_state = {float(max_health): 1.0}
    stk_probs = {}

    shot = 0
    max_shots_limit = 25  # Guard against infinite loops with extreme low damage

    while current_state and shot < max_shots_limit:
        shot += 1
        next_state = {}
        kill_prob = 0.0

        for rem_hp, state_prob in current_state.items():
            for zone, p_hit in norm_probs.items():
                if p_hit <= 0:
                    continue

                new_hp = rem_hp - dmgs[zone]
                branch_prob = state_prob * p_hit

                if new_hp <= _EPS:
                    kill_prob += branch_prob
                else:
                    # Rounding to 2 decimals prevents floating point state bloat
                    rounded_hp = round(new_hp, 2)
                    next_state[rounded_hp] = next_state.get(rounded_hp, 0.0) + branch_prob

        if kill_prob > 0:
            stk_probs[shot] = kill_prob

        current_state = next_state

    return stk_probs


import math

def get_stk_requirement(n_shots: int, damage: float, profile: dict,
                        max_health: int = 100) -> str:
    """
    Computes precise, human-readable minimum requirements for an N-shot kill,
    distinguishing Head, Torso, and Limb thresholds dynamically.
    """
    _EPS = 1e-9
    d_h = damage * profile.get("H", 1.0)
    d_t = damage * profile.get("T", 1.0)
    d_l = damage * profile.get("L", 1.0)
    has_custom_torso = "T" in profile and not math.isclose(d_t, d_l)

    # -------------------------------------------------------------
    # 1. Pure Limbs Kill
    # -------------------------------------------------------------
    if n_shots * d_l >= max_health - _EPS:
        if has_custom_torso and d_t < d_l - _EPS:
            # Torso penalty subcase
            if n_shots * d_t >= max_health - _EPS:
                return "All Torso / Any Body (Worst Case)"
            min_l = math.ceil((max_health - n_shots * d_t - _EPS) / (d_l - d_t))
            max_t = n_shots - min_l
            if min_l == n_shots:
                return f"All {n_shots} Limbs (0 Torso)"
            return f"At least {min_l} Limbs (Max {max_t} Torso)"
        return "All Torso / Limbs"

    # -------------------------------------------------------------
    # 2. Torso Buffed: Body Hits Alone (No Headshots Needed)
    # -------------------------------------------------------------
    if has_custom_torso and d_t > d_l + _EPS:
        if n_shots * d_t >= max_health - _EPS:
            min_t = math.ceil((max_health - n_shots * d_l - _EPS) / (d_t - d_l))
            if min_t == n_shots:
                return f"All {n_shots} Torso hits (0 Limbs)"
            return f"At least {min_t} Torso hit{'s' if min_t > 1 else ''} (+ {n_shots - min_t} Limbs)"

    # -------------------------------------------------------------
    # 3. Headshots are Mandatory (Body alone < 100 HP)
    # -------------------------------------------------------------
    best_body = max(d_l, d_t)
    worst_body = min(d_l, d_t)

    # Minimum headshots assuming best possible body hits fill the rest
    min_h = math.ceil((max_health - n_shots * best_body - _EPS) / (d_h - best_body))
    min_h = max(1, min_h)

    if min_h == n_shots:
        return f"All {n_shots} Headshot{'s' if n_shots > 1 else ''}"

    # If torso is standard/buffed (d_t >= d_l):
    if not has_custom_torso or d_t >= d_l - _EPS:
        # Check if hitting torso is strictly necessary for min_h headshots
        # (i.e. would min_h headshots + all limbs fail?)
        if min_h * d_h + (n_shots - min_h) * d_l < max_health - _EPS:
            # How many torso hits needed alongside min_h headshots?
            rem_hp = max_health - (min_h * d_h) - ((n_shots - min_h) * d_l)
            needed_t = math.ceil((rem_hp - _EPS) / (d_t - d_l))
            return f"At least {min_h} Head + {needed_t} Torso"
        else:
            return f"At least {min_h} Headshot{'s' if min_h > 1 else ''} (+ {n_shots - min_h} Body)"

    # If torso is penalized (d_t < d_l):
    else:
        # If filling with worst body (torso) still kills:
        if min_h * d_h + (n_shots - min_h) * worst_body >= max_health - _EPS:
            return f"At least {min_h} Headshot{'s' if min_h > 1 else ''} (+ {n_shots - min_h} Body)"
        else:
            # Max torsos tolerated alongside min_h headshots
            rem_dmg = (min_h * d_h + (n_shots - min_h) * d_l) - max_health
            max_t = math.floor((rem_dmg + _EPS) / (d_l - d_t))
            return f"At least {min_h} Head (+ Limbs, Max {max_t} Torso)"


# =====================================================================
# TTK & Expectation Helpers
# =====================================================================

def ttk_seconds(num_shots: int, rpm: float) -> float:
    """Time in seconds to fire num_shots. First shot is instant (0 sec)."""
    if num_shots <= 1:
        return 0.0
    return (num_shots - 1) * (60.0 / rpm)


def best_ttk(damage: float, profile: dict, rpm: float, max_health: int = DEFAULT_MAX_HEALTH) -> float:
    """Fastest achievable TTK at this damage (pure headshots)."""
    d_head = damage * profile["H"]
    min_shots = math.ceil(max_health / d_head)
    return ttk_seconds(min_shots, rpm)


def worst_ttk(damage: float, profile: dict, rpm: float, max_health: int = DEFAULT_MAX_HEALTH) -> float:
    """Slowest achievable TTK at this damage (weakest zone)."""
    weakest_dmg = min(damage * multi for multi in profile.values())
    max_shots = math.ceil(max_health / weakest_dmg)
    return ttk_seconds(max_shots, rpm)


def expected_stk(stk_probs: dict) -> float:
    """Calculates E[STK] = sum(N * P(NSK))."""
    return sum(n * p for n, p in stk_probs.items())


def expected_ttk(stk_probs: dict, rpm: float) -> float:
    """Calculates E[TTK] in seconds from the STK probability distribution."""
    return sum(ttk_seconds(n, rpm) * p for n, p in stk_probs.items())


# =====================================================================
# Tree-based Combinations (Preserved for Reference & Testing)
# =====================================================================

def shot_combinations(damage: float, profile: dict, max_health: int = DEFAULT_MAX_HEALTH) -> dict:
    """
    Returns all exact ordered shot sequences that achieve an elimination
    on precisely shot N (target was alive on shot N-1, dies on shot N).
    Returns: {N: [('L', 'L', 'L', 'H'), ...]}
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
    """All achievable STK counts at a specific distance (e.g. [3, 4])."""
    labels = profile.values()
    min_n = math.ceil(max_health / (damage * max(labels)))
    max_n = math.ceil(max_health / (damage * min(labels)))
    return list(range(min_n, max_n + 1))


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


# =====================================================================
# Main Execution (Clean Probability & Stat Display)
# =====================================================================

if __name__ == "__main__":
    import data_loader

    GUN_IDS = ["mgv176"]  # Replace with desired weapon IDs in your data
    SAMPLE_DISTANCES = [0, 50, 100, 150]

    # Standard landed hit probability distribution
    DEFAULT_HIT_PROBS = {
        "H": 0.10,
        "T": 0.56,
        "L": 0.34
    }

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
            probs = calculate_stk_probabilities(dmg, profile, DEFAULT_HIT_PROBS)
            e_stk = expected_stk(probs)
            e_ttk = expected_ttk(probs, rpm)

            print(f"\nDistance: {dist:>3} studs | Base Damage: {dmg:.2f}")
            print(f"  Theoretical Bounds: Best TTK = {best_ttk(dmg, profile, rpm):.3f}s | Worst TTK = {worst_ttk(dmg, profile, rpm):.3f}s")
            print(f"  Expected Metrics:   eSTK = {e_stk:.2f} shots | eTTK = {e_ttk:.3f}s")
            print("  STK Breakdown:")

            for n_shots, p in sorted(probs.items()):
                ttk = ttk_seconds(n_shots, rpm)
                req = get_stk_requirement(n_shots, dmg, profile)
                print(f"    - {n_shots}SK ({ttk:.3f}s): {p * 100:5.1f}% | {req}")