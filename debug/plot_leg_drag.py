#!/usr/bin/env python3
import re
import argparse
from pathlib import Path
import matplotlib.pyplot as plt


LINE_RE = re.compile(
    r"\[LegDrag\]\s+body_idx=(?P<body>\d+)\s+v_env0=\((?P<vx>-?\d+\.\d+),(?P<vy>-?\d+\.\d+),(?P<vz>-?\d+\.\d+)\)\s+"
    r"F_env0=\((?P<Fx>-?\d+\.\d+),(?P<Fy>-?\d+\.\d+),(?P<Fz>-?\d+\.\d+)\)"
)


def load_series(log_path: Path, target_body: int):
    t = []
    vx, vy, vz = [], [], []
    Fx, Fy, Fz = [], [], []
    step = 0
    with log_path.open("r") as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            body = int(m.group("body"))
            if body != target_body:
                continue
            step += 1
            t.append(step)
            vx.append(float(m.group("vx")))
            vy.append(float(m.group("vy")))
            vz.append(float(m.group("vz")))
            Fx.append(float(m.group("Fx")))
            Fy.append(float(m.group("Fy")))
            Fz.append(float(m.group("Fz")))
    return t, (vx, vy, vz), (Fx, Fy, Fz)


def plot_series(t, v, F, title_prefix: str):
    comp = ["x", "y", "z"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for i in range(3):
        ax = axes[i]
        ax2 = ax.twinx()
        ax.plot(t, v[i], label=f"v{comp[i]}", color="tab:blue")
        ax2.plot(t, F[i], label=f"F{comp[i]}", color="tab:red")
        ax.set_ylabel(f"v{comp[i]} (m/s)", color="tab:blue")
        ax2.set_ylabel(f"F{comp[i]} (N)", color="tab:red")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{title_prefix} - {comp[i]}")
    axes[-1].set_xlabel("samples")
    fig.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot leg drag velocity and force for one rigid body")
    parser.add_argument("--log", type=str, default=str(Path(__file__).resolve().parents[1] / "logs" / "leg_drag_debug.txt"),
                        help="path to leg_drag_debug.txt")
    parser.add_argument("--body", type=int, default=0, help="rigid body index to plot")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f"Log not found: {log_path}")

    t, v, F = load_series(log_path, args.body)
    if len(t) == 0:
        raise RuntimeError(f"No records found for body_idx={args.body} in {log_path}")
    plot_series(t, v, F, title_prefix=f"body_idx={args.body}")


if __name__ == "__main__":
    main()


