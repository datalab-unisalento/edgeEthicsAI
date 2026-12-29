#!/usr/bin/env python3
"""Turn device runs into LaTeX tables for the paper (written to paper/generated/).

Inputs : results/<label>/{host.json,timing.json,confirm.npz,decisions_confirm.json}
         results/<label>-ort/...   (ONNX Runtime runs, same layout, see scripts/run_ort.py)
Outputs: paper/generated/pilot-decisions.tex      per-candidate evidence, reference device (numpy)
         paper/generated/pilot-matrix.tex         decision of every candidate on every device (numpy)
         paper/generated/pilot-matrix-ort.tex     the same for ONNX Runtime runs
         paper/generated/pilot-hardware.tex       timing, and flips/|dp| of each reference model
                                                  against the reference of its own runtime
                                                  on the reference host (--ref, default asus-nuc14)
         paper/generated/pilot-diagnostics.tex    extended run-level diagnostics (calibration,
                                                  threshold-free, flip direction) of --first
         paper/generated/pilot-model-diagnostics.tex  model-level diagnostics (recourse,
                                                  noise robustness)

Usage:  python3 -I scripts/make_tables.py [--first asus-nuc14] [--ref asus-nuc14]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
PAPER_GEN = os.path.normpath(os.path.join(ROOT, "..", "paper", "generated"))
sys.path.insert(0, ROOT)

ABBR = {"adopt": "adopt", "defer": "defer", "reject or modify": "reject"}

# a different pre-trained model, not a compression of the reference: kept out of
# the candidate tables and reported as a one-line remark in the paper (Sec. 07)
NOT_COMPRESSION = {"distilbert"}


def runs():
    out = {}
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "*"))):
        if os.path.isfile(os.path.join(d, "decisions_confirm.json")):
            out[os.path.basename(d)] = d
    return out


def adult_runs(dirs: dict) -> dict:
    """Runs of the Adult pilot (CivilComments runs are hf-*, case-study runs am16/am8)."""
    return {l: d for l, d in dirs.items()
            if not l.startswith("hf-") and not l.startswith("am16") and not l.startswith("am8")}


def hf_runs(dirs: dict) -> dict:
    return {l: d for l, d in dirs.items() if l.startswith("hf-")}


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%")


def decisions_table(rep, label):
    lines = [r"\begin{tabularx}{\textwidth}{@{}lrrrrrrl@{}}", r"\toprule",
             r"Candidate & Acc. & Worst $\Delta^F$ (pp) & Max $\Phi$ (\%) & Min Agr & Conf $F$ & Conf $X$ & Decision\\",
             r"\midrule"]
    for r in rep["candidates"]:
        if r["candidate"] == "ref" or r["candidate"] in NOT_COMPRESSION:
            continue
        fl = max(v for v in r["flip_rate"].values() if v is not None)
        ag = min(v for v in r["agreement"].values() if v is not None)
        lines.append(
            f"{esc(r['candidate'])} & {r['accuracy']:.3f} & {100 * r['delta_harm_worst']:+.1f} "
            f"& {100 * fl:.1f} & {ag:.3f} & {r['conf_fairness']:.2f} & {r['conf_explanations']:.2f} "
            f"& {ABBR[r['action']]}\\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    return "\n".join(lines) + "\n"


def case_study_table(reps: dict, labels: list, timings: dict):
    """Case-study table (paper Sec. 07, keyword spotting): one block per sample
    rate (columns: worst group harm, confidence bounds, decision), with the
    measured latency and energy of the reference and int8 at the bottom."""
    nb = len(labels)
    cols = "".join("rrrr" for _ in labels)
    lines = [rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}l{cols}l@{{}}}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{esc(rate)}}}" for rate in labels) + r"\\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 4 * i, 5 + 4 * i)
                      for i in range(nb))]
    sub = ["Worst $\\Delta^F$", "Conf $F$", "Conf $X$", "Decision"] * nb
    lines += [" & " + " & ".join(sub) + r"\\", r"\midrule"]
    for r in reps[labels[0]]["candidates"]:
        if r["candidate"] == "ref":
            continue
        cells = []
        for l in labels:
            rep = next(x for x in reps[l]["candidates"] if x["candidate"] == r["candidate"])
            cells += [f"{100 * rep['delta_harm_worst']:+.1f}", f"{rep['conf_fairness']:.2f}",
                      f"{rep['conf_explanations']:.2f}", ABBR[rep["action"]]]
        lines.append(f"{esc(r['candidate'])} & " + " & ".join(cells) + r"\\")
    lines.append(r"\midrule")
    for n in ("ref", "int8"):
        cells = []
        for l in labels:
            t = timings[l][n]
            e = t["energy_j_per_inference"]
            e_txt = "n/a" if e is None else f"{e:.2e}"
            cells += [f"{t['latency_ms_median']:.3f}", e_txt]
        lines.append(f"{esc(n)} & \\multicolumn{{2}}{{c}}{{{cells[0]}\\,ms, "
                     f"{cells[1]}\\,J}} & \\multicolumn{{2}}{{c}}{{{cells[2]}\\,ms, "
                     f"{cells[3]}\\,J}}\\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    return "\n".join(lines) + "\n"


def matrix_table(reps: dict, labels: list):
    """Rows: candidates; columns: devices. A missing candidate on a runtime shows as --."""
    cands = []
    for l in labels:
        for r in reps[l]["candidates"]:
            if r["candidate"] != "ref" and r["candidate"] not in NOT_COMPRESSION \
                    and r["candidate"] not in cands:
                cands.append(r["candidate"])
    head = " & ".join(esc(l) for l in labels)
    lines = [rf"\begin{{tabular}}{{@{{}}l{'c' * len(labels)}@{{}}}}", r"\toprule",
             rf"Candidate & {head}\\", r"\midrule"]
    for c in cands:
        cells = []
        for l in labels:
            row = next((r for r in reps[l]["candidates"] if r["candidate"] == c), None)
            cells.append("--" if row is None else ABBR[row["action"]])
        lines.append(esc(c) + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def hardware_table(dirs: dict, ref_label: str):
    """One row per run. Flips and max |dp| compare each reference model with the
    reference of the same runtime on the reference host."""
    refs = {}
    for key, name in (("", ref_label), ("-ort", ref_label + "-ort")):
        if name in dirs:
            z = np.load(os.path.join(dirs[name], "confirm.npz"))
            refs[key] = (z["pred_ref"], z["proba_ref"])
    lines = [r"\begin{tabularx}{\textwidth}{@{}lXXXXXX@{}}", r"\toprule",
             r"Device & Runtime & Ref.\ latency (ms) & int8 latency (ms) & Energy (J/inf.) "
             r"& Ref.\ flips vs reference host (\%) & Max $|\Delta p|$ vs reference host\\",
             r"\midrule"]
    for label, d in dirs.items():
        key = "-ort" if label.endswith("-ort") else ""
        if key not in refs:
            continue
        ref_pred, ref_proba = refs[key]
        dev = label[:-4] if key else label
        with open(os.path.join(d, "timing.json")) as fh:
            tm = json.load(fh)
        z = np.load(os.path.join(d, "confirm.npz"))
        flips = float(np.mean(z["pred_ref"] != ref_pred)) * 100
        dp = float(np.max(np.abs(z["proba_ref"] - ref_proba)))
        e = tm["ref"]["energy_j_per_inference"]
        e_txt = "n/a" if e is None else f"{e:.2e}"
        runtime = "ONNX Runtime" if key else "numpy"
        lines.append(f"{esc(dev)} & {runtime} & {tm['ref']['latency_ms_median']:.4f} & "
                     f"{tm['int8']['latency_ms_median']:.4f} & {e_txt} & {flips:.2f} & {dp:.1e}\\\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    return "\n".join(lines) + "\n"


def diagnostics_table(run_dir: str):
    """Extended per-candidate diagnostics from diagnostics.json (P3, per group).

    Columns: the paired Delta FNR of the worst group with its bootstrap
    interval, the threshold-free Delta AUC, the worst-group Brier change,
    the largest selection-rate shift, and the worst-group flip direction
    (added FN and added FP, both benefit -> harm).
    """
    path = os.path.join(run_dir, "diagnostics.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        rep = json.load(fh)["candidates"]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Candidate & $\Delta^{\mathrm{FN}}$ (pp) & $\Delta$AUC (pp) "
             r"& $\Delta$Brier (pp) & Sel.\ shift (pp) & Add.\ FN (pp) & Add.\ FP (pp)\\",
             r"\midrule"]
    for name, c in rep.items():
        if name == "ref" or name in NOT_COMPRESSION:
            continue
        _, ci = max(c["delta_fnr_ci"].items(), key=lambda kv: kv[1]["point"])
        ref_b = c.get("brier_ref_group")
        brier_d = (max(c["brier"][g] - ref_b[g] for g in c["brier"]) if ref_b
                   else max(gv - c["brier_ref"] for gv in c["brier"].values()))
        sel = max(abs(v) for v in c["selection_rate_shift"].values())
        afn = max(c["flips"]["added_fn"].values())
        afp = max(c["flips"]["added_fp"].values())
        lines.append(
            f"{esc(name)} & {100 * ci['point']:+.1f} [{100 * ci['lo']:+.1f},{100 * ci['hi']:+.1f}] "
            f"& {100 * c['auc_delta']:+.2f} & {100 * brier_d:+.2f} & {100 * sel:+.2f} "
            f"& {100 * afn:+.2f} & {100 * afp:+.2f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def model_diagnostics_table(path: str):
    """Model-level diagnostics: recourse, membership-inference attack, noise."""
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        rep = json.load(fh)["candidates"]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"Candidate & \multicolumn{3}{c}{Recourse $R^{\mathrm{FN}}_g$} "
             r"& \multicolumn{3}{c}{Noise flips (\%)}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"& $n$ ref. & not found & mean cost & $\sigma{=}.05$ & $\sigma{=}.10$ "
             r"& $\sigma{=}.20$\\", r"\midrule"]
    for name, c in rep.items():
        rec = c["recourse"]
        n_ref = sum(rec["n_refused"].values())
        nf = max(v for v in rec["not_found"].values() if v is not None)
        cost = max(v for v in rec["mean_cost"].values() if v is not None)
        noise = [max(c["noise"]["levels"][f"sigma_{s}"]["flip_rate_group"].values()) for s in (0.05, 0.1, 0.2)]
        lines.append(
            f"{esc(name)} & {n_ref:,}".replace(",", r"\,") +
            f" & {100 * nf:.0f}\\% & {cost:.2f} "
            f"& {100 * noise[0]:.1f} & {100 * noise[1]:.1f} & {100 * noise[2]:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="asus-nuc14", help="device whose decisions are tabled in detail")
    ap.add_argument("--ref", default="asus-nuc14")
    args = ap.parse_args()
    all_dirs = runs()
    if not all_dirs:
        sys.exit("no results/<label>/decisions_confirm.json found; run evaluate.py first")
    reps = {}
    for l, d in all_dirs.items():
        with open(os.path.join(d, "decisions_confirm.json")) as fh:
            reps[l] = json.load(fh)
    dirs = adult_runs(all_dirs)
    reps_adult = {l: reps[l] for l in dirs}
    numpy_labels = [l for l in reps_adult if not l.endswith("-ort")]
    ort_labels = [l for l in reps_adult if l.endswith("-ort")]
    first = args.first if args.first in reps_adult else numpy_labels[0]
    os.makedirs(PAPER_GEN, exist_ok=True)
    with open(os.path.join(PAPER_GEN, "pilot-decisions.tex"), "w") as fh:
        fh.write(f"% generated by implementation/scripts/make_tables.py from results/{first}\n")
        fh.write(decisions_table(reps_adult[first], first))
    with open(os.path.join(PAPER_GEN, "pilot-matrix.tex"), "w") as fh:
        fh.write("% generated by implementation/scripts/make_tables.py (numpy runs)\n")
        fh.write(matrix_table(reps_adult, numpy_labels))
    if ort_labels:
        with open(os.path.join(PAPER_GEN, "pilot-matrix-ort.tex"), "w") as fh:
            fh.write("% generated by implementation/scripts/make_tables.py (ONNX Runtime runs)\n")
            fh.write(matrix_table(reps_adult, ort_labels))
    with open(os.path.join(PAPER_GEN, "pilot-hardware.tex"), "w") as fh:
        fh.write("% generated by implementation/scripts/make_tables.py\n")
        fh.write(hardware_table(dirs, args.ref))
    diag = diagnostics_table(dirs.get(first, ""))
    if diag:
        with open(os.path.join(PAPER_GEN, "pilot-diagnostics.tex"), "w") as fh:
            fh.write(f"% generated by implementation/scripts/make_tables.py from results/{first}/diagnostics.json\n")
            fh.write(diag)
    model_diag = model_diagnostics_table(os.path.join(ROOT, "results", "model-diagnostics.json"))
    if model_diag:
        with open(os.path.join(PAPER_GEN, "pilot-model-diagnostics.tex"), "w") as fh:
            fh.write("% generated by implementation/scripts/make_tables.py from results/model-diagnostics.json\n")
            fh.write(model_diag)
    # CivilComments pilot tables (labelled hf-*), decisions + diagnostics
    hfs = hf_runs({l: os.path.join(ROOT, "results", l) for l in reps if l.startswith("hf-")})
    if hfs:
        # the tabled run is the one with the competent candidates added
        # (labelled -competent); fall back to the alphabetically first
        first_hf = next((l for l in sorted(hfs) if "competent" in l), sorted(hfs)[0])
        with open(os.path.join(hfs[first_hf], "decisions_confirm.json")) as fh:
            hf_rep = json.load(fh)
        with open(os.path.join(PAPER_GEN, "hf-decisions.tex"), "w") as fh:
            fh.write(f"% generated by implementation/scripts/make_tables.py from results/{first_hf}\n")
            fh.write(decisions_table(hf_rep, first_hf))
        hf_diag = diagnostics_table(hfs[first_hf])
        if hf_diag:
            with open(os.path.join(PAPER_GEN, "hf-diagnostics.tex"), "w") as fh:
                fh.write(f"% generated by implementation/scripts/make_tables.py from results/{first_hf}/diagnostics.json\n")
                fh.write(hf_diag)
        if len(hfs) >= 2:                       # a matrix needs at least two devices
            # the cross-device matrix compares the recipes that ran on both
            # devices; the competent rerun is a same-device extension
            hf_matrix = {l[len("hf-"):]: reps[l] for l in hfs if "competent" not in l}
            if len(hf_matrix) >= 2:
                with open(os.path.join(PAPER_GEN, "hf-matrix.tex"), "w") as fh:
                    fh.write("% generated by implementation/scripts/make_tables.py (CivilComments runs)\n")
                    fh.write(matrix_table(hf_matrix, sorted(hf_matrix)))
    # keyword-spotting case study (labels am16-*, am8-*): one combined table
    ams = {l: all_dirs[l] for l in all_dirs if l.startswith("am16") or l.startswith("am8")}
    if len(ams) >= 2:
        picked, reps_c, tim_c = [], {}, {}
        for rate, pref in (("16 kHz", "am16"), ("8 kHz", "am8")):
            cands = [l for l in sorted(ams) if l.startswith(pref) and not l.endswith("-ort")]
            if not cands:
                cands = [l for l in sorted(ams) if l.startswith(pref)]
            if cands:
                picked.append(rate)
                reps_c[rate] = reps[cands[0]]
                with open(os.path.join(ams[cands[0]], "timing.json")) as fh:
                    tim_c[rate] = json.load(fh)
        if len(picked) == 2:
            with open(os.path.join(PAPER_GEN, "case-decisions.tex"), "w") as fh:
                fh.write("% generated by implementation/scripts/make_tables.py (keyword-spotting case study)\n")
                fh.write(case_study_table(reps_c, picked, tim_c))
    print("numpy:", ", ".join(numpy_labels), "| ort:", ", ".join(ort_labels), "| tables written to", PAPER_GEN)


if __name__ == "__main__":
    main()
