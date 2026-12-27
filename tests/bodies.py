"""Makes ready movements for several bodies and says in numbers how they turned out. Not one of the tests: it takes minutes.

python tests/bodies.py walk,chair_sit alex,short      every movement for every body; without names a good dozen of them for all bodies"""

import sys

import neuralmotion as nm
from neuralmotion import figure
from neuralmotion.body import Body

NAMES = "walk,jog,turn_around,wave,clap,squat,jumping_jack,chair_sit,chair_drink,sofa_read,bed_sleep,door_open,pick_up,shower_hair,teeth_brush,cushion_hug"


def bodies():
    sam = figure.load("sam")
    return dict(
        sam=lambda: sam,
        alex=lambda: figure.load("alex"),
        short=lambda: figure.variant(sam, 0.88, 0.96),
        heavy=lambda: figure.variant(sam, 1.12, 1.04, 0.035),
        plain=figure.figure,
    )


if __name__ == "__main__":
    names, who = (sys.argv[1:] + ["", ""])[:2]
    made = bodies()
    print(f"{'':14}{'':8}" + "".join(f"{k:>18}" for k in ("slide_worst_mm", "under_floor_mm", "inside_mm", "beyond_joints_deg", "fastest_deg_s")))
    for w in who.split(",") if who else made:
        body = Body(made[w]())
        for n in (names or NAMES).split(","):
            r = nm.report(nm.make(n, body), body)
            print(
                f"{n:14}{w:8}"
                + "".join(f"{r[k]:18}" for k in ("slide_worst_mm", "under_floor_mm", "inside_mm", "beyond_joints_deg", "fastest_deg_s")),
                flush=True,
            )
