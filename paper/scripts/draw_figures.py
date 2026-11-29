"""Draw vector paper figures from the algorithm and existing trajectory snapshots."""
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

PAPER = Path(__file__).resolve().parent.parent
OUT = PAPER / "figures"
BLUE, ORANGE, DARK, GREY = "#245A81", "#B55C29", "#24343E", "#6B7276"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10,
                     "mathtext.fontset": "cm", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})


def interface():
    fig = plt.figure(figsize=(6.8, 5.7))
    ax = fig.add_axes([.01, .01, .98, .98])
    ax.set(xlim=(0, 10), ylim=(0, 8.6)); ax.axis("off")
    def box(x, y, w, h, label, active=False, skipped=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.07",
            edgecolor=BLUE if active else GREY,
            facecolor="#EDF4F8" if active else "#F6F6F5",
            linewidth=1.1, linestyle="--" if skipped else "-"))
        ax.text(x+w/2, y+h/2, label, ha="center", va="center",
                color=BLUE if active else DARK, fontsize=10, linespacing=1.25)
    def arrow(x, top, bottom):
        ax.annotate("", xy=(x,bottom), xytext=(x,top),
                    arrowprops=dict(arrowstyle="-|>", color=DARK, lw=1.05))
    ax.text(.05, 8.36, "(a) Executed planning paths", fontweight="bold", fontsize=11)
    columns = [(.15,"Native two-step"), (3.55,"Native horizon-one routing"), (6.95,"SHSE")]
    for left,title in columns:
        center=left+1.43
        ax.text(center,7.96,title,ha="center",fontsize=10.2,fontweight="bold",
                color=BLUE if title=="SHSE" else DARK)
        arrow(center,6.70,6.44); arrow(center,5.30,5.04); arrow(center,3.90,3.64)
        box(left,2.90,2.86,.68,"10 physical steps",active=title=="SHSE")
    box(.15,6.76,2.86,.88,"Generated L3 subgoal")
    box(.15,5.36,2.86,1.02,"L2 solve: horizon 2\nOrdinary L3 projection")
    box(.15,3.96,2.86,1.02,"Next L2 state + macro\nNative L1: horizon 2")
    box(3.55,6.76,2.86,.88,"True task goal\nin L2 space")
    box(3.55,5.36,2.86,1.02,"L2 solve skipped\nGenerated chain cleared",skipped=True)
    box(3.55,3.96,2.86,1.02,"Native L1: horizon 2\nDense L2 goal cost")
    box(6.95,6.76,2.86,.88,"Generated L3 subgoal\nRetained or refreshed",active=True)
    box(6.95,5.36,2.86,1.02,"Explicit L2: horizon 1\nDense L3 projection",active=True)
    box(6.95,3.96,2.86,1.02,"Next L2 state + macro\nNative L1: horizon 2")
    ax.text(5,2.57,"Current observation initializes every active solve.",
            ha="center",fontsize=9.5,color=GREY)
    ax.text(.05,2.12,"(b) SHSE target-management window",fontweight="bold",fontsize=11)
    ax.annotate("",xy=(9.65,1.61),xytext=(.40,1.61),
                arrowprops=dict(arrowstyle="-|>",color=DARK,lw=1.05))
    for x,label in [(1,"$t_0$"),(5,"$t_0+10$"),(9,"$t_0+20$")]:
        ax.plot([x,x],[1.50,1.72],color=DARK,lw=1)
        ax.text(x,1.86,label,ha="center",fontsize=11)
    ax.text(1,1.30,"Store target",ha="center",fontsize=9.5)
    ax.text(5,1.30,"Eligible replanning boundary",ha="center",fontsize=9.5)
    ax.text(9,1.30,"Target expires",ha="center",fontsize=9.5)
    ax.text(2.7,.89,"Native first segment",ha="center",fontsize=9.5)
    ax.text(7.2,.82,"Persistent: retained target\nRefreshed: current target",
            ha="center",va="center",fontsize=9.5,color=BLUE)
    ax.text(5,.22,"One L2 prediction step = 10 physical steps in the evaluated configurations.",
            ha="center",fontsize=9.3,color=GREY)
    fig.savefig(OUT/"shse_interface.pdf",bbox_inches="tight",pad_inches=.03)
    fig.savefig(OUT/"shse_interface.png",dpi=200,bbox_inches="tight",pad_inches=.03)
    plt.close(fig)


def cases():
    """Show the same recorded task: H-JEPA fails and persistent SHSE succeeds."""
    provenance = json.loads((PAPER / "data/CASE_PROVENANCE.json").read_text())
    frames_meta = json.loads((PAPER / "data/CASE_FRAMES_PROVENANCE.json").read_text())
    for filename, meta in [("case_trajectories.npz", provenance), ("case_frames.npz", frames_meta)]:
        assert hashlib.sha256((PAPER/"data"/filename).read_bytes()).hexdigest() == meta["snapshot_sha256"]
    data = np.load(PAPER / "data/case_trajectories.npz")
    frames = np.load(PAPER / "data/case_frames.npz")
    lookup = {r["key"]: r for r in frames_meta["frames"]}
    selection = json.loads((OUT / "CASE_FRAME_SELECTION.json").read_text())
    selected_path = PAPER / selection["image"]
    assert hashlib.sha256(selected_path.read_bytes()).hexdigest() == selection["image_sha256"]
    case = next(c for c in provenance["cases"] if c["tag"] == "rescue")
    assert not case["outcomes"]["B"]["success"] and case["outcomes"]["FIXED"]["success"]
    geometry = json.loads((OUT / "MAZE_GEOMETRY.json").read_text())
    grid, unit = np.asarray(geometry["maze_map"]), geometry["maze_unit"]
    goal, start = data["rescue_goal"], data["rescue_start"]
    shown = np.concatenate([data[f"rescue_{arm}_xy"] for arm in ("B", "FIXED")]+[goal[None]])
    lo, hi = shown.min(0), shown.max(0)
    center, half = (lo+hi)/2, (hi-lo).max()/2+.55*unit
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":9}):
        fig = plt.figure(figsize=(7.0,4.7), facecolor="white")
        for col, (arm, color, title) in enumerate([
                ("B", BLUE, "(a) H-JEPA: failure"),
                ("FIXED", ORANGE, "(b) SHSE: success")]):
            left = .025 + .505*col
            fig.text(left,.975,title,fontsize=11,weight="bold",va="top",color=color)
            ax = fig.add_axes([left+.025,.435,.415,.49])
            for i,j in np.argwhere(grid == 1):
                ax.add_patch(Rectangle((j*unit-geometry["offset_x"]-unit/2,
                    i*unit-geometry["offset_y"]-unit/2),unit,unit,
                    facecolor="#E9EDF0",edgecolor="white",lw=.8))
            xy = data[f"rescue_{arm}_xy"]
            ax.plot(xy[:,0],xy[:,1],color=color,lw=1.9,
                    ls="--" if arm == "B" else "-",zorder=3)
            ax.plot(*xy[-1],marker="s",ms=5,color=color,zorder=5)
            ax.scatter(*start,facecolors="white",edgecolors=DARK,s=35,zorder=6)
            ax.scatter(*goal,marker="*",color=DARK,s=95,zorder=6)
            ax.annotate("Start",start,xytext=(-4,-14),textcoords="offset points",
                        ha="right",fontsize=8,color=DARK)
            ax.annotate("Goal",goal,xytext=(-2,9),textcoords="offset points",
                        ha="center",fontsize=8,color=DARK)
            ax.set(xlim=(center[0]-half,center[0]+half),
                   ylim=(center[1]-half,center[1]+half),aspect="equal")
            ax.tick_params(labelsize=7,length=2,pad=2)
            ax.spines[["top","right"]].set_visible(False)
            status = "Episode result: failure at t = 350" if arm == "B" else "Episode result: success at t = 222"
            fig.text(left,.365,status,fontsize=9,color=color,weight="bold")
            for k in range(3):
                key = f"rescue_{arm}_{k}"
                ax = fig.add_axes([left+.151*k,.105,.139,.235])
                frame = plt.imread(selected_path) if key == selection["frame_key"] else frames[key]
                step = selection["physical_step"] if key == selection["frame_key"] else lookup[key]["physical_step"]
                ax.imshow(frame,interpolation="nearest")
                ax.set(xticks=[],yticks=[])
                for sp in ax.spines.values():sp.set_color(color);sp.set_linewidth(.8)
                ax.text(.5,-.055,f"t = {step}",transform=ax.transAxes,
                        ha="center",va="top",fontsize=8,color=GREY)
        for suffix in ("pdf","svg","png"):
            fig.savefig(OUT/f"execution_cases.{suffix}",dpi=220,bbox_inches="tight",pad_inches=.04)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cases()
    provenance_path = OUT/"PROVENANCE.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["source_script"] = "scripts/draw_figures.py"
    provenance["case_frames_provenance"] = "data/CASE_FRAMES_PROVENANCE.json"
    provenance["figures"]["figures/execution_cases.pdf"] = hashlib.sha256((OUT/"execution_cases.pdf").read_bytes()).hexdigest()
    provenance["figure2_display"] = {
        "checkpoint": 42, "task": 8, "case": "Existing first audited rescue identity",
        "methods": ["B", "FIXED"], "original_frames_shown": 6,
        "outcomes": {"B": "failure at 350", "FIXED": "success at 222"},
        "frame_times": {"B": [10,100,345], "FIXED": [10,100,160]},
        "frame_selection": "figures/CASE_FRAME_SELECTION.json",
        "note": "Qualitative outcome-selected example; unchanged aggregate rescue/loss evidence remains in the manuscript."
    }
    provenance["scope"] = "User-supplied Figure 1 preserved byte for byte; Figure 2 shows the same original task where H-JEPA fails and SHSE succeeds, using saved observations and paths without new model or simulator execution."
    provenance_path.write_text(json.dumps(provenance,indent=2)+"\n")
    print("Wrote recorded simulation cases; user Figure 1 untouched.")
