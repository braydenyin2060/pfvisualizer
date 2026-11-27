import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import mplcursors

import data_loader
import stkandttkcalculator as calculator
import score_calculator as scorer

X_MAX = 300  # furthest range (studs) to graph


def sample_score_curve(data: dict, gun_id, transitions: dict = calculator.DEFAULT_TRANSITIONS):
    """Score (0–100) and full result dict at every whole stud from 0..X_MAX."""
    xs = list(range(X_MAX + 1))
    ys = []
    results = []
    for x in xs:
        gun = scorer.build_gun(data, gun_id, x)
        weights = scorer.weights_at_distance(x, scorer.WEIGHTS_BY_DISTANCE)
        res = scorer.score_weapon(gun, weights, transitions=transitions)
        ys.append(res["score"])
        results.append((gun, res))
    return xs, ys, results


def plot_score(
    data: dict,
    gun_list: list,
    transitions: dict = calculator.DEFAULT_TRANSITIONS,
    tie_margin: float = 0.25,
):
    """
    Plots overall weapon score across 0..X_MAX studs, coloring segments by
    whichever weapon leads at that distance, with interactive mplcursors hover.
    """
    ax = plt.gca()

    lines = []      # (matplotlib line, gun dict)
    curves = {}     # gun_id -> list of scores, index = stud
    details = {}    # gun_id -> list of (gun_at_dist, score_result), index = stud

    for gun in gun_list:
        gid = gun["gun_id"]
        xs, ys, res_list = sample_score_curve(data, gid, transitions=transitions)
        curves[gid] = ys
        details[gid] = res_list
        line, = ax.plot(xs, ys, label=gun["gun_name"], linewidth=5)
        lines.append((line, gun))

    # Color each 1-stud segment by whichever gun has the higher score at that range
    INDICATOR_Y = 3.0  # Pinned near the bottom of the 0–105 y-axis

    if len(gun_list) >= 2:
        id1, id2 = gun_list[0]["gun_id"], gun_list[1]["gun_id"]
        c1, c2 = lines[0][0].get_color(), lines[1][0].get_color()

        indicator_segments = {}
        for start in range(X_MAX):
            end = start + 1
            s1, s2 = curves[id1][start], curves[id2][start]
            if abs(s1 - s2) <= tie_margin:
                color = "gray"
            elif s1 > s2:
                color = c1
            else:
                color = c2

            indicator_segments.setdefault(color, []).append(
                [[start, INDICATOR_Y], [end, INDICATOR_Y]]
            )

        for color, segs in indicator_segments.items():
            ax.add_collection(LineCollection(segs, colors=color, linewidths=6))

    ax.set_xlabel("Range (studs)")
    ax.set_ylabel("Score (0–100)")
    ax.set_title("Weapon Score vs. Range")
    ax.set_xlim(0, X_MAX)
    ax.set_ylim(0, 105)
    ax.legend()

    cursor = mplcursors.cursor([line for line, _ in lines], hover=True)
    guide_line = ax.axvline(x=0, linewidth=1, linestyle="--", visible=False)

    @cursor.connect("add")
    def on_add(sel):
        x, _ = sel.target
        stud = max(0, min(X_MAX, round(x)))
        guide_line.set_xdata([x, x])
        guide_line.set_visible(True)

        text = f"Range: {stud} studs\n\n"
        for _, gun in lines:
            gid = gun["gun_id"]
            gun_at_dist, res = details[gid][stud]
            stk_probs = calculator.calculate_stk_probabilities(
                gun_at_dist["damage"],
                gun_at_dist["damage_profile"],
                transitions=transitions,
            )
            e_ttk = calculator.expected_ttk(stk_probs, gun_at_dist["rpm"])
            cats = res["categories"]

            text += (
                f"{gun['gun_name']} — Score: {res['score']:.2f}\n"
                f"  Dmg: {gun_at_dist['damage']:.1f} | eTTK: {e_ttk:.3f}s\n"
                f"  TTK: {cats['ttk']:.1f} | Recoil: {cats['recoil']:.1f} | Hand: {cats['handling']:.1f}\n"
                f"  Uptime: {cats['uptime']:.1f} | KPM: {cats['kills_per_mag']:.1f} | Pen: {cats['wall_pen']:.1f} | Vel: {cats['muzzle_velocity']:.1f}\n\n"
            )

        sel.annotation.set_text(text.strip())
        plt.gcf().canvas.draw_idle()

    def on_mouse_move(event):
        was_visible = guide_line.get_visible()
        hovering = False
        if event.inaxes == ax:
            hovering = any(line.contains(event)[0] for line, _ in lines)
            if hovering:
                guide_line.set_xdata([event.xdata, event.xdata])
        guide_line.set_visible(hovering)
        if hovering or was_visible:
            plt.gcf().canvas.draw_idle()

    plt.gcf().canvas.mpl_connect("motion_notify_event", on_mouse_move)
    plt.show()

if __name__ == "__main__":
    data = data_loader.load_all("data")

    # Replace with any two valid assault rifle gun_ids from your dataset
    GUN_IDS = [
            "ak12", "g11k2"
        ]

    gun_list = [data_loader.get_gun_info(data, gid)["gun"] for gid in GUN_IDS]

    plt.figure(figsize=(11, 6))
    plot_score(data, gun_list)