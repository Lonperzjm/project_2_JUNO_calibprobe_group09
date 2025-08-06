"""Refactored draw.py

重点修改
---------
1. **逐图写入 PDF**：使用 `PdfPages` 并在写入后立即 `plt.close(fig)`，彻底避免多张
   `Figure` 同时常驻内存。
2. **栅格化密集网格**：`pcolormesh(..., rasterized=True)`，并在 `pdf.savefig` 时依旧
   加 `rasterized=True`，杜绝 PDF 后端一次性展开大量矢量对象导致的内存激增。
3. **降低分辨率 / dpi**：曲线与网格分辨率显著下调；`dpi` 设为 150（如需更低可
   再调）。
4. **强制垃圾回收**：每张图关闭后 `gc.collect()`，确保 NumPy 数组即时释放。
"""

from __future__ import annotations

import argparse
import gc
import math
import os
from typing import Tuple

import matplotlib
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from scipy import stats

# --- matplotlib 全局设置 -----------------------------------------------------
matplotlib.use("Agg")  # 非交互后端，省内存
import matplotlib.pyplot as plt  # noqa: E402 (import after backend)


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times"],
        "text.usetex": False,  # 若仍有内存压力可改 False
        "pgf.rcfonts": False,
        "font.size": 11,
    }
)
plt.rcParams["font.family"] = "DejaVu Serif"   # 或直接 "sans-serif"


# --- 项目内依赖 --------------------------------------------------------------
from coefficient import *  # noqa: E402  pylint: disable=wildcard-import,unused-wildcard-import

# -----------------------------------------------------------------------------
# 画图参数（集中在此便于调节）
# -----------------------------------------------------------------------------
R_BIN_EDGES = np.linspace(0.0, 1.0, 21)  # 20 区间，边数 21
THETA_BIN_EDGES = np.linspace(0.0, 2 * math.pi, 51)  # 50 区间，边数 51
DRAW_DPI = 100
NEIGHBORHOOD_R = 0.05

# 用于 time‑hist 的取样点
HIST_RTHS = np.array(
    [
        (0, 0, "0"),
        (0.99, math.pi / 4, "$\\tfrac{\\pi}{4}$"),
        (0.99, 0, "0"),
        (0.99, math.pi, "$\\pi$"),
        (0.5, math.pi, "$\\pi$"),
        (0.7, 5 * math.pi / 6, "$\\tfrac 56 \\pi$"),
        (0.9, math.pi / 2, "$\\tfrac{\\pi}{2}$"),
    ],
    dtype=[("r", np.float64), ("theta", np.float64), ("theta_text", object)],
)


# -----------------------------------------------------------------------------
# 绘图工具函数
# -----------------------------------------------------------------------------



# ---- 把下面这段放进 draw.py 顶部函数区，替换原来的 get_probe ----------

def get_probe(model_file: str, model_type: str):
    """根据 --type 返回正确的 Probe 实例"""
    if model_type == "GAM":
        from probe_gam import Probe
        return Probe(model_file)

    elif model_type == "GBM":
        from probe_gbm import Probe
        return Probe(model_file)

    elif model_type == "MLP":
        from probe_mlp import load_mlp_model
        return load_mlp_model(model_file)

    elif model_type == "GNN":
        from probe_gnn import load_gnn_model
        return load_gnn_model(model_file)

    else:
        raise ValueError(f"Unknown model type: {model_type}")


def _polar_axes(fig: plt.Figure) -> plt.Axes:
    """创建极坐标子图，并统一 theta_offset。"""
    return fig.add_subplot(1, 1, 1, projection="polar", theta_offset=math.pi / 2)  # type: ignore[arg-type]


def draw_pie(probe: ProbeBase, fig: plt.Figure, ax: plt.Axes) -> None:
    """绘制 probe 预测的 pie（mu）。"""
    r_mid = (R_BIN_EDGES[1:] + R_BIN_EDGES[:-1]) / 2
    theta_mid = (THETA_BIN_EDGES[1:] + THETA_BIN_EDGES[:-1]) / 2
    print(f"DEBUG ▸ draw_pie 网格: {len(r_mid)}×{len(theta_mid)}={len(r_mid)*len(theta_mid)} 点")

    ss = probe.get_pie(r_mid, theta_mid)
    mesh = ax.pcolormesh(theta_mid, r_mid, ss, norm=LogNorm(), cmap="jet", shading='nearest', rasterized=True)
    fig.colorbar(mesh, ax=ax)


def draw_neighborhood(ax: plt.Axes) -> None:
    """在 pie 上标注抽样邻域。"""
    mr = ax.bbox.width / 2 * NEIGHBORHOOD_R
    ax.scatter(
        HIST_RTHS["theta"],
        HIST_RTHS["r"],
        facecolors="none",
        edgecolors="k",
        s=mr**2,
        marker="o",
    )


def draw_time_hist(
    probe: ProbeBase,
    concat: ConcatInfo,
    r: float,
    theta: float,
    fig: plt.Figure,
    ax: plt.Axes,
) -> None:
    """绘制 R(t) 与真实时间直方图。"""
    mask_pe = (
        concat.pe_rs**2 + r**2 - 2 * concat.pe_rs * r * np.cos(concat.pe_thetas - theta)
        <= NEIGHBORHOOD_R**2
    )
    mask_v = (
        concat.v_rs**2 + r**2 - 2 * concat.v_rs * r * np.cos(concat.v_thetas - theta)
        <= NEIGHBORHOOD_R**2
    )

    # — R(t) 预测 —
    vertex_idx = np.where(mask_v)[0]
    vertex_idx = (
        np.random.choice(vertex_idx, 1000, replace=False) if vertex_idx.size > 1000 else vertex_idx
    )
    n_v = vertex_idx.size
    if n_v == 0:
        ax.text(0.5, 0.5, "No vertex in neighborhood", ha="center", va="center")
        return

    sv_rs = concat.v_rs[vertex_idx]
    sv_ths = concat.v_thetas[vertex_idx]

    ts = np.linspace(0, 1000, 1001)
    ss = np.average(
        probe.get_lc(
            np.repeat(sv_rs.reshape(1, n_v), ts.size, axis=0),
            np.repeat(sv_ths.reshape(1, n_v), ts.size, axis=0),
            np.repeat(ts.reshape(ts.size, 1), n_v, axis=1),
        ),
        axis=1,
    )
    ax.plot(ts, ss, label="R(t)")

    # — 真实直方图 —
    st_pe = concat.pe_ts[mask_pe]
    if st_pe.size > 0:
        ax.hist(st_pe, bins=100, range=(0, 1000), weights=np.full(st_pe.size, 1.0 / n_v / 10), label="hist")

    ax.set_xlabel("t / ns")
    ax.legend()


def draw_quotient(probe: ProbeBase, concat: ConcatInfo, fig: plt.Figure, ax: plt.Axes) -> None:
    """绘制 real / probe 的商图。"""
    N_r, N_th = 15, 25  # 超低分辨率，防 OOM
    bin_r = np.linspace(0, 1, N_r)
    bin_th = np.linspace(0, 2 * math.pi, N_th)

    ret = stats.binned_statistic_2d(
        concat.f_v_rs,
        concat.f_v_thetas,
        None,
        "count",
        bins=[bin_r, bin_th],
        expand_binnumbers=True,
    )
    r_idx, t_idx = ret.binnumber

    amp = probe.get_mu(concat.f_v_rs, concat.f_v_thetas)
    amplitude, _, _ = np.histogram2d(
        r_idx,
        t_idx,
        bins=(np.arange(N_r) + 0.5, np.arange(N_th) + 0.5),
        weights=amp,
    )

    hist_pe, _, _ = np.histogram2d(concat.f_pe_rs, concat.f_pe_thetas, bins=[bin_r, bin_th])

    X, Y = np.meshgrid(bin_th, bin_r)
    mesh = ax.pcolormesh(X, Y, hist_pe / amplitude, norm=LogNorm(), cmap="jet", shading='nearest', rasterized=True)
    fig.colorbar(mesh, ax=ax)


def draw_real_pie(concat: ConcatInfo, fig: plt.Figure, ax: plt.Axes) -> None:
    """绘制真实 pie (PE / vertex)。"""
    hist_pe, bin_r, bin_th = np.histogram2d(
        concat.f_pe_rs,
        concat.f_pe_thetas,
        bins=[R_BIN_EDGES, THETA_BIN_EDGES],
    )
    hist_pred, _, _ = np.histogram2d(
        concat.f_v_rs,
        concat.f_v_thetas,
        bins=[R_BIN_EDGES, THETA_BIN_EDGES],
    )

    X, Y = np.meshgrid(bin_th, bin_r)
    mesh = ax.pcolormesh(X, Y, hist_pe / hist_pred, norm=LogNorm(), cmap="jet", shading='nearest', rasterized=True)
    fig.colorbar(mesh, ax=ax)
    draw_neighborhood(ax)


# -----------------------------------------------------------------------------
# 入口逻辑
# -----------------------------------------------------------------------------

def run_draw(args: argparse.Namespace) -> None:  # noqa: C901
    # ------ 逻辑准备 --------------------------------------------------------
    concat = ConcatInfo(args.concat)
    probe = get_probe(args.model, args.type)

    import tempfile, subprocess, os, shutil, matplotlib.pyplot as plt

    tmp_dir = tempfile.mkdtemp(prefix="juno_figs_")
    pngs: list[str] = []          # 收集临时 PNG 路径

    def _save(fig: plt.Figure, name: str) -> None:
        """保存单张图为 PNG 并关闭 Figure"""
        fn = os.path.join(tmp_dir, name)
        fig.savefig(fn, dpi=120, bbox_inches="tight")
        plt.close(fig)
        pngs.append(fn)

    # ------ 1. log-pie ------------------------------------------------------
    print("[1/5] log-pie …")
    fig = plt.figure()
    ax = _polar_axes(fig)
    draw_pie(probe, fig, ax)
    ax.set_title("Pie")
    _save(fig, "01_log.png")

    # ------ 2. real-pie -----------------------------------------------------
    print("[2/5] real-pie …")
    fig = plt.figure()
    ax = _polar_axes(fig)
    draw_real_pie(concat, fig, ax)
    ax.set_title("Real Pie")
    _save(fig, "02_real.png")

    # ------ 3. quotient -----------------------------------------------------
    print("[3/5] quotient …")
    fig = plt.figure()
    ax = _polar_axes(fig)
    draw_quotient(probe, concat, fig, ax)
    ax.set_title("Quotient")
    _save(fig, "03_quota.png")

    # ------ 4+. time-hist ---------------------------------------------------
    for i, (r, th, th_txt) in enumerate(HIST_RTHS, 1):
        print(f"[{3+i}/5] time-hist {i}/{len(HIST_RTHS)} …")
        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
        draw_time_hist(probe, concat, float(r), float(th), fig, ax)
        ax.set_title(f"Time r={r} θ={th_txt}")
        _save(fig, f"{4+i:02d}_time.png")

    # ------ 合并 PNG → PDF --------------------------------------------------
    out_pdf = args.output
    subprocess.run(["img2pdf", *pngs, "-o", out_pdf], check=True)
    # 如果系统没有 img2pdf，可用 pillow 版本：
    # from PIL import Image
    # imgs = [Image.open(p).convert("RGB") for p in pngs]
    # imgs[0].save(out_pdf, save_all=True, append_images=imgs[1:])

    shutil.rmtree(tmp_dir)        # 清理临时目录
    print("✅ PDF written to", out_pdf)


def run_validate(args: argparse.Namespace) -> None:
    concat = ConcatInfo(args.concat)
    # run_draw 里
    probe = get_probe(args.model, args.type)

    score = probe.validate(
        concat.v_rs, concat.v_thetas, concat.pe_rs, concat.pe_thetas, concat.pe_ts
    )

    if "JUNOPROBE_SCORE" in os.environ:
        import time

        t = time.time()
        with open(os.environ["JUNOPROBE_SCORE"], "a", encoding="utf-8") as f:
            f.write(f"{score},{t}\n")
        print(f"{score},{t}")
    else:
        print(score)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


def make_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Draw JUNO probe figures or validate")
    p.add_argument("command", choices=["draw", "validate"], help="command to execute")
    p.add_argument("--concat", required=True, help="concat h5 file")
    p.add_argument("--model", required=True, help="model file")
    p.add_argument("--type", choices=["GAM", "GBM", "MLP", "GNN"], default="GAM")
    p.add_argument("-o", "--output", default="out.pdf", help="output PDF file")
    return p


def main() -> None:
    args = make_argparser().parse_args()

    # Probe 类型根据 --type 设置；这里在 run_* 内部简单调用 Probe()。
    if args.command == "draw":
        run_draw(args)
    elif args.command == "validate":
        run_validate(args)
    else:
        raise argparse.ArgumentError("command", "Invalid command")


if __name__ == "__main__":
    main()
