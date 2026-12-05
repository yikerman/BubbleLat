"""Print reproducible summary tables from wandb for paper/main.tex:
  1. Reconstruction: per-field VRMSE, mean VRMSE, vapor-mask IoU/frac_err, spectral bands
  2. Linear readout at 64x: 4 scalar R^2, fluid acc, linear & decoder vapor-map IoU
  3. ViTAE 64x ablations (group "vit_ablation") alongside the 4-field raw-dfun MSE baseline

    uv run python scripts/tables.py
"""

import numpy as np
from scatter import FAMILIES, FIELDS, PROBES, UNTRAINED

from bubblelat.metrics import BANDS
from bubblelat.runs import latest_runs

FAMILY_ORDER = list(FAMILIES)


def mean_std(runs: list, fn) -> tuple[float, float]:
    vals = np.array([fn(r.summary) for r in runs], dtype=float)
    return float(np.nanmean(vals)), float(np.nanstd(vals))


def label_main(group: str, name: str, run) -> tuple[str, str]:
    family = group if group in FAMILIES else name.split("-")[0]
    loss = run.config["model"]["loss"] or {}
    beta = loss.get("init_args", {}).get("beta")
    text = FAMILIES[family][0] + (f" b={beta}" if beta else "")
    return family, text


def print_recon(entries: list) -> None:
    print("=== Reconstruction (test, physical units) ===")
    hdr = (f"{'ratio':>5s}  {'model':20s} {'n':>2s}  {'dfun':>6s} {'temp':>6s} {'velx':>6s} "
           f"{'vely':>6s} {'mean':>6s}  {'vIoU':>6s} {'vFrac':>6s}  "
           f"{'low':>6s} {'mid':>6s} {'high':>6s}")
    print(hdr)
    for comp, family, text, runs in entries:
        if family in UNTRAINED:
            continue
        vrmse = [mean_std(runs, lambda s, f=f: s[f"test/vrmse/{f}"])[0] for f in FIELDS]
        vmean, _ = mean_std(runs, lambda s: np.mean([s[f"test/vrmse/{f}"] for f in FIELDS]))
        viou, _ = mean_std(runs, lambda s: s.get("test/vapor/iou", np.nan))
        vfrac, _ = mean_std(runs, lambda s: s.get("test/vapor/frac_err", np.nan))
        spec = [mean_std(runs, lambda s, b=b: np.mean([s[f"test/spec_{b}/{f}"] for f in FIELDS]))[0]
                for b in BANDS]
        print(f"{comp:4d}x  {text:20s} {len(runs):2d}  "
              f"{vrmse[0]:6.3f} {vrmse[1]:6.3f} {vrmse[2]:6.3f} {vrmse[3]:6.3f} {vmean:6.3f}  "
              f"{viou:6.3f} {vfrac:6.4f}  {spec[0]:6.3f} {spec[1]:6.3f} {spec[2]:6.3f}")


def print_probe(entries: list) -> None:
    print("\n=== Linear readout at 64x (test) ===")
    hdr = (f"{'model':20s} {'n':>2s}  {'vFrac':>6s} {'iface':>6s} {'bubb':>6s} {'Twall':>6s} "
           f"{'fluid':>6s}  {'mapLin':>6s} {'mapDec':>6s}")
    print(hdr)
    for comp, _, text, runs in entries:
        if comp != 64:
            continue
        cols = [mean_std(runs, lambda s, p=p: s.get(f"probe/{p}", np.nan))[0] for p in PROBES]
        fluid, _ = mean_std(runs, lambda s: s.get("probe/fluid_acc", np.nan))
        mlin, _ = mean_std(runs, lambda s: s.get("probe/vapor_map_iou", np.nan))
        mdec, _ = mean_std(runs, lambda s: s.get("probe/vapor_map_iou_decoder", np.nan))
        print(f"{text:20s} {len(runs):2d}  "
              f"{cols[0]:6.3f} {cols[1]:6.3f} {cols[2]:6.3f} {cols[3]:6.3f} {fluid:6.3f}  "
              f"{mlin:6.3f} {mdec:6.3f}")


def print_group(all_runs: dict, target_group: str, title: str) -> None:
    rows = []
    for (group, name), runs in all_runs.items():
        if group == target_group or (group == "vit_vae" and name.startswith("vitae-")):
            tag = "baseline (MSE, raw)" if group == "vit_vae" else runs[0].id.split("-")[-2]
            rows.append((group != "vit_vae", tag, runs))
    if not any(is_target for is_target, _, _ in rows):
        return
    print(f"\n=== {title} ===")
    hdr = (f"{'variant':22s} {'n':>2s}  {'dfun':>6s} {'temp':>6s} {'velx':>6s} {'vely':>6s}  "
           f"{'vIoU':>6s}  {'probe4':>6s} {'Twall':>6s} {'mapLin':>6s} {'mapDec':>6s}")
    print(hdr)
    for _, tag, runs in sorted(rows, key=lambda r: (r[0], r[1])):
        v = [mean_std(runs, lambda s, f=f: s.get(f"test/vrmse/{f}", np.nan))[0] for f in FIELDS]
        viou, _ = mean_std(runs, lambda s: s.get("test/vapor/iou", np.nan))
        p4, _ = mean_std(runs, lambda s: np.mean([s.get(f"probe/{p}", np.nan) for p in PROBES]))
        tw, _ = mean_std(runs, lambda s: s.get("probe/wall_temp", np.nan))
        mlin, _ = mean_std(runs, lambda s: s.get("probe/vapor_map_iou", np.nan))
        mdec, _ = mean_std(runs, lambda s: s.get("probe/vapor_map_iou_decoder", np.nan))

        def fmt(x):
            return "   ---" if np.isnan(x) else f"{x:6.3f}"
        print(f"{tag:22s} {len(runs):2d}  "
              f"{fmt(v[0])} {fmt(v[1])} {fmt(v[2])} {fmt(v[3])}  "
              f"{fmt(viou)}  {fmt(p4)} {fmt(tw)} {fmt(mlin)} {fmt(mdec)}")


def main() -> None:
    all_runs = latest_runs("test/vrmse/dfun", "probe/vapor_frac")
    entries = []
    for (group, name), runs in all_runs.items():
        if group in {"vit_ablation", "vit_recon", "vit_p16", "vit_highfreq"}:
            continue
        family, text = label_main(group, name, runs[0])
        comp = round(runs[0].config["model/compression"])
        entries.append((comp, family, text, runs))
    entries.sort(key=lambda e: (e[0], FAMILY_ORDER.index(e[1]), e[2]))

    print_recon(entries)
    print_probe(entries)
    print_group(all_runs, "vit_ablation", "ViTAE 64x ablations (Wave 1, test)")
    print_group(all_runs, "vit_recon", "ViTAE 64x max-recon sweep (Wave 2, test)")
    print_group(all_runs, "vit_p16", "ViTAE 64x p16/p32/scale sweep (Wave 3, test)")
    print_group(all_runs, "vit_highfreq", "ViTAE 64x high-freq / temp refinement (Wave 4, test)")


if __name__ == "__main__":
    main()
