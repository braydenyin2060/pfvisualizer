"""
Expected time-to-kill (TTK) when each landed hit can be a head (H), torso (T)
or limb (L) hit with some probability.

Inputs come straight from the rest of the pipeline:
    damage  = damage_at_range(...)      # base damage at the range of interest
    profile = hit_profile(...)          # {"H": 1.6, "T": 1.3, "L": 1.0}
    rpm     = get_rpm(...)

A hit distribution is a dict like {"H": 0.10, "T": 0.56, "L": 0.34}. It is
"normalized to landed hits only": misses are NOT in it (see hit_chance).
Percentages (10, 56, 34) work too; everything is re-normalized to sum to 1.

Kill timing depends on the ORDER of hits: H T H kills on hit 3 even though
the set {H, H, T} kills on hit 2 in the order H H T. So a combination's chance
of killing on hit N counts only the orderings whose last hit is the one that
finishes the target (combo_kill_probability). Summed over every combination
that can kill on hit N, this equals the exact kill_probabilities() value.
"""

from collections import Counter
from math import factorial

DEFAULT_MAX_HEALTH = 100
_EPS = 1e-9  # guards float error when damage lands exactly on max_health

# From your archetype table (fractions of LANDED hits).
DISTRIBUTIONS = {
    "sniper":    {"H": 0.2, "T": 0.49, "L": 0.34},
    "automatic": {"H": 0.10, "T": 0.56, "L": 0.34},
}


# --------------------------------------------------------------- distributions
def normalize_distribution(dist: dict) -> dict:
    """Validates a hit distribution and rescales it to sum to 1."""
    if not dist:
        raise ValueError("Hit distribution is empty.")
    if any(p < 0 for p in dist.values()):
        raise ValueError("Hit distribution has a negative probability.")
    total = sum(dist.values())
    if total <= 0:
        raise ValueError("Hit distribution sums to zero.")
    return {label: p / total for label, p in dist.items()}


def align_distribution(dist: dict, labels) -> dict:
    """
    Makes the distribution match the hit types this gun actually has.
    hit_profile() drops "T" when torso damage equals limb damage, so any
    probability on a label the gun doesn't have is folded into "L" (the 1.0x
    baseline). Labels the gun has but the distribution lacks get 0.
    """
    labels = list(labels)
    out = {label: 0.0 for label in labels}
    for label, p in normalize_distribution(dist).items():
        if label in out:
            out[label] += p
        elif "L" in out:
            out["L"] += p
        else:
            raise ValueError(f"Can't place hit type '{label}': gun has {labels} and no 'L'.")
    return out

def ttk_percentile(by_hits: list, q: float) -> float:
    """
    TTK that a fraction q of kills are as fast as or faster than, from the
    "by_hits" list. q = 0.1 is a fast-but-realistic kill, q = 0.9 a slow-but-
    realistic one. Steadier than best_ttk / worst_ttk when the extremes are
    very unlikely.
    """
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1].")
    cumulative = 0.0
    for _, p, ttk in by_hits:
        cumulative += p
        if cumulative >= q - 1e-12:
            return ttk
    return by_hits[-1][2]

# ---------------------------------------------------------------------- score
# Weights for (expected, slow tail, fast tail). Normalized to sum to 1.
DEFAULT_SCORE_WEIGHTS = {"expected": 0.675, "slow": 0.125, "fast": 0.2}
DEFAULT_SLOWEST_TTK = 0.5   # seconds; a TTK this slow (or slower) scores 0 points


def ttk_to_points(ttk: float, slowest_ttk: float = DEFAULT_SLOWEST_TTK) -> float:
    """
    Linear 0-100 points for one TTK: 0 s -> 100, slowest_ttk or slower -> 0.
    slowest_ttk is a judgment call, so tune it to taste.
    """
    if slowest_ttk <= 0:
        raise ValueError("slowest_ttk must be positive.")
    return 100.0 * max(0.0, 1.0 - ttk / slowest_ttk)


def ttk_score_details(damage: float, profile: dict, rpm: float,
                      distribution: dict = DISTRIBUTIONS["automatic"],
                      weights: dict = DEFAULT_SCORE_WEIGHTS,
                      slowest_ttk: float = DEFAULT_SLOWEST_TTK,
                      slow_q: float = 0.9, fast_q: float = 0.1,
                      max_health: float = DEFAULT_MAX_HEALTH, hit_chance: float = 1.0) -> dict:
    """
    Everything behind ttk_score(): the three TTKs, the points each earned, and
    the final score. The "slow" and "fast" tails are the slow_q / fast_q
    percentiles (default P90 / P10); pass slow_q=1.0 and fast_q=1e-9 to use
    the absolute worst and best case instead.
    """
    w = normalize_distribution(weights)           # same validate-and-rescale logic
    for key in ("expected", "slow", "fast"):
        w.setdefault(key, 0.0)

    r = expected_ttk(damage, profile, rpm, distribution, max_health, hit_chance)
    ttks = {
        "expected": r["expected_ttk"],
        "slow": ttk_percentile(r["by_hits"], slow_q),
        "fast": ttk_percentile(r["by_hits"], fast_q),
    }
    points = {k: ttk_to_points(v, slowest_ttk) for k, v in ttks.items()}
    score = sum(w[k] * points[k] for k in ttks)
    return {"score": score, "ttk": ttks, "points": points, "weights": w}


def ttk_score(damage: float, profile: dict, rpm: float, **kwargs) -> float:
    """
    Aggregate TTK performance, 0-100 (higher is better). A gun that kills in
    one hit every time has TTK 0 and scores exactly 100. Takes the same
    arguments as ttk_score_details().

    NOTE: one-hit kills always score 100 whatever the rpm or range, so this
    rates snipers very generously.
    """
    return ttk_score_details(damage, profile, rpm, **kwargs)["score"]


# --------------------------------------------------------- run on real guns
def _load_calculator():
    """Your calculator module (renamed copy first, then the original file name)."""
    try:
        import stkandttkcalculator as calculator
    except ImportError:
        import stkandttkcalculator as calculator
    return calculator


def score_guns(data: dict, category: str, distances, distribution: dict, calculator) -> tuple:
    """
    Scores every gun in `category` (matched against the guns table's
    "category" column, ignoring case and spaces) at each distance.
    Returns (rows, skipped): rows sorted best average score first; skipped
    lists (gun_name, reason) for guns with missing data, e.g. no multipliers.
    """
    needed = ("gun_names", "damage_ranges", "damage_multis", "fire_modes")
    absent = [key for key in needed if key not in data]
    if absent:
        raise KeyError(f"data has no {absent}; it contains {list(data.keys())}. "
                       "Change the key names in score_guns() to match load_all().")

    guns = data["gun_names"]
    chosen = guns[guns["category"].astype(str).str.strip().str.lower() == category.strip().lower()]
    if chosen.empty:
        found = sorted(guns["category"].dropna().astype(str).unique())
        raise ValueError(f"No guns with category '{category}'. Categories found: {found}")

    rows, skipped = [], []
    for _, gun in chosen.iterrows():
        gun_id = gun["gun_id"]
        try:
            profile = calculator.hit_profile(data["damage_multis"], gun_id)
            rpm = calculator.get_rpm(data["fire_modes"], gun_id)
            results = {}
            for distance in distances:
                damage = calculator.damage_at_range(data["damage_ranges"], gun_id, distance)
                details = ttk_score_details(damage, profile, rpm, distribution)
                results[distance] = {"score": details["score"], "ttk": details["ttk"]["expected"]}
        except (ValueError, KeyError) as error:
            skipped.append((gun["gun_name"], str(error)))
            continue
        average = sum(r["score"] for r in results.values()) / len(results)
        rows.append({"gun_name": gun["gun_name"], "results": results, "average": average})

    rows.sort(key=lambda row: row["average"], reverse=True)
    return rows, skipped


def main():
    import data_loader

    CATEGORY = "Assault Rifle"       # must match a value in guns.csv's category column
    DISTANCES = (20, 50, 100, 150, 200)        # studs
    DISTRIBUTION = DISTRIBUTIONS["automatic"]

    data = data_loader.load_all("data")
    rows, skipped = score_guns(data, CATEGORY, DISTANCES, DISTRIBUTION, _load_calculator())

    rows.sort(key=lambda row: row["results"][20]["score"], reverse=True)

    print(f"{CATEGORY}s: TTK score 0-100 (expected TTK) at each distance\n")
    print(f"{'Gun':<22}" + "".join(f"{str(d) + ' studs':>20}" for d in DISTANCES) + f"{'average':>10}")
    for row in rows:
        cells = "".join(
            f"{row['results'][d]['score']:>9.2f} ({row['results'][d]['ttk']:.3f}s)" for d in DISTANCES
        )
        print(f"{row['gun_name']:<22}{cells}{row['average']:>10.2f}")

    if skipped:
        print("\nSkipped (missing data):")
        for name, reason in skipped:
            print(f"  {name}: {reason}")

    


if __name__ == "__main__":
    main()