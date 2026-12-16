#!/usr/bin/env python
"""Referee between `adcgo -fano -fano-fragments` and `adcgo -cap` for one vacancy.

    fano_cap_referee.py fano.json cap.json [cap2.json ...] [--de 0.15] [--json out.json]

Both runs fragment the vacancy: -fano-fragments lists every QMQ root holding the hole with
its own width, -cap every stabilized pole (and the bound states with no pole). This matches
them by energy and says, per state, whether the two widths agree.

Several CAP documents (different boxes or windows) are treated as repeats of one
measurement: a pole counts only if it is found in every one of them (same energy within
--de/5), its width is their mean, and their scatter is its uncertainty. With one document
the uncertainty is the gap between the pole's uncorrected and first-order-corrected widths.

The two methods do not fragment the hole identically (Fano's roots are eigenstates of QMQ,
CAP's poles of the whole matrix), so one Fano fragment may stand for several close poles.
Every pole within --de of a fragment is assigned to the nearest fragment, and a fragment is
compared with its whole cluster: summed weight, weight-averaged width. Poles and bound
states holding less than --wmin of the vacancy are ignored, as -fano-qmin ignores roots.

Verdicts
  agree       |Gamma_fano - Gamma_cap| <= the combined uncertainty (never tighter than --rel)
  DISAGREE    outside it, with both sides reliable
  fano?       the Fano fragment carries a reliability flag
  cap?        the CAP width is not converged (corrected vs uncorrected, or box scatter, > --cap-rel)
  bound       CAP finds no pole for this state and Fano has no width, or one below --bound meV
  FANO-ONLY   Fano gives a width where CAP has a bound state or nothing
  CAP-ONLY    a CAP pole with no Fano fragment within --de (lower -fano-qmin / raise -fano-qroots)

The QMQ energy is the pole position without the level shift, so --de must cover that shift;
a match is also required to be the nearest unclaimed state.
"""

import argparse
import json
import sys


def load_cap(path):
    d = json.load(open(path))
    poles = []
    for c in d.get("candidates", []):
        r, k = c.get("resonance"), c.get("corrected")
        if not r:
            continue
        poles.append({
            "e": r["energy_ev"], "w": r["vacancy_weight"], "g": r["width_mev"],
            "gc": k["width_mev"] if k else None, "v": r.get("velocity_mev"),
        })
    bound = [{"e": b["energy_ev"], "w": b["vacancy_weight"]} for b in d.get("bound") or []]
    return d, poles, bound


def merge_caps(caps, de):
    """Poles present in every CAP document, with mean width and scatter."""
    base = caps[0][1]
    out = []
    for p in base:
        group = [p]
        for _, poles, _ in caps[1:]:
            near = [q for q in poles if abs(q["e"] - p["e"]) <= de / 5]
            if not near:
                group = None
                break
            group.append(min(near, key=lambda q: abs(q["e"] - p["e"])))
        if group is None:
            out.append(dict(p, n=1, sig=None, missing=True))
            continue
        gs = [q["g"] for q in group]
        mean = sum(gs) / len(gs)
        spread = (max(gs) - min(gs)) if len(gs) > 1 else None
        corr = [abs(q["g"] - q["gc"]) for q in group if q["gc"] is not None]
        # Several boxes: their scatter IS the measurement of the CAP error. The first-order
        # corrected width is used only when there is a single run to judge from: it moves
        # by tens of meV between boxes on poles whose uncorrected width is stable.
        sig = spread if spread is not None else (max(corr) if corr else None)
        out.append({"e": sum(q["e"] for q in group) / len(group),
                    "w": sum(q["w"] for q in group) / len(group),
                    "g": mean, "sig": sig, "n": len(group), "missing": False,
                    "gs": gs})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fano")
    ap.add_argument("cap", nargs="+")
    ap.add_argument("--de", type=float, default=0.15, help="energy matching tolerance, eV")
    ap.add_argument("--rel", type=float, default=0.15, help="relative floor of the agreement band")
    ap.add_argument("--cap-rel", type=float, default=0.30, help="CAP width scatter above which it is not converged")
    ap.add_argument("--bound", type=float, default=1.0, help="Fano width (meV) below which a state counts as bound")
    ap.add_argument("--wmin", type=float, default=0.05, help="smallest vacancy share of a CAP pole or bound state considered")
    ap.add_argument("--json", help="write the table as JSON")
    a = ap.parse_args()

    fd = json.load(open(a.fano))
    frags = fd.get("fragments")
    if not frags:
        sys.exit(f"{a.fano}: no fragments table; run adcgo -fano with -fano-fragments")
    caps = [load_cap(p) for p in a.cap]
    for (d, _, _), p in zip(caps, a.cap):
        if d.get("vacancy_orbital") != fd.get("vacancy"):
            sys.exit(f"{p}: vacancy orbital {d.get('vacancy_orbital')} but the Fano run has {fd.get('vacancy')}")
    poles = merge_caps(caps, a.de)
    bound = caps[0][2]

    poles = [p for p in poles if p["w"] >= a.wmin]
    bound = [b for b in bound if b["w"] >= a.wmin]
    # every pole goes to its nearest fragment within --de; a fragment faces its cluster
    cluster = {}
    for i, p in enumerate(poles):
        near = [(abs(p["e"] - f["energy_ev"]), j) for j, f in enumerate(frags)
                if abs(p["e"] - f["energy_ev"]) <= a.de]
        if near:
            cluster.setdefault(min(near)[1], []).append(i)
    merged, owner = [], {}
    for j, idx in cluster.items():
        ps = [poles[i] for i in idx]
        w = sum(p["w"] for p in ps)
        sig = None
        if all(p["sig"] is not None for p in ps):
            sig = sum(p["w"] * p["sig"] for p in ps) / w
        owner[j] = len(merged)
        merged.append({"e": sum(p["w"] * p["e"] for p in ps) / w, "w": w,
                       "g": sum(p["w"] * p["g"] for p in ps) / w, "sig": sig,
                       "n": len(ps), "missing": any(p["missing"] for p in ps),
                       "members": [(p["e"], p["w"], p["g"], p["sig"]) for p in ps]})
    for i, p in enumerate(poles):
        if not any(i in idx for idx in cluster.values()):
            merged.append(dict(p, n=1, members=[(p["e"], p["w"], p["g"], p["sig"])]))
    poles = merged

    rows, used = [], set()
    for j, f in sorted(enumerate(frags), key=lambda jf: -jf[1]["weight"]):
        cand = [(0.0, owner[j])] if j in owner else []
        fano_ok = not f.get("flags")
        has_width = not f.get("error")
        row = {"fano_e": f["energy_ev"], "fano_w": f["weight"],
               "fano_g": f["width_mev"] if has_width else None,
               "fano_sig": f.get("width_sigma_mev") if has_width else None,
               "fano_flags": f.get("flags") or []}
        if cand:
            _, i = min(cand)
            used.add(i)
            p = poles[i]
            row.update(cap_e=p["e"], cap_w=p["w"], cap_g=p["g"], cap_sig=p["sig"], cap_n=p["n"],
                       cap_members=p["members"])
            cap_ok = (not p["missing"]) and (p["sig"] is None or p["sig"] <= a.cap_rel * abs(p["g"]))
            if not has_width:
                row["verdict"] = "CAP-ONLY (no Fano width)"
            else:
                band = max((f.get("width_sigma_mev") or 0) + (p["sig"] or 0),
                           a.rel * max(abs(p["g"]), abs(f["width_mev"])))
                diff = abs(f["width_mev"] - p["g"])
                row["band"] = band
                if not cap_ok:
                    row["verdict"] = "cap?"
                elif not fano_ok:
                    row["verdict"] = "fano?" + ("" if diff <= band else " (and differs)")
                else:
                    row["verdict"] = "agree" if diff <= band else "DISAGREE"
        else:
            nb = [b for b in bound if abs(b["e"] - f["energy_ev"]) <= a.de]
            if nb:
                b = min(nb, key=lambda b: abs(b["e"] - f["energy_ev"]))
                row.update(cap_e=b["e"], cap_w=b["w"])
            if (not has_width) or abs(f["width_mev"]) < a.bound:
                row["verdict"] = "bound" if nb else "bound (Fano); CAP silent"
            else:
                row["verdict"] = "FANO-ONLY" + (" (CAP: bound)" if nb else "")
        rows.append(row)
    for i, p in enumerate(poles):
        if i not in used:
            rows.append({"cap_e": p["e"], "cap_w": p["w"], "cap_g": p["g"], "cap_sig": p["sig"],
                         "cap_n": p["n"], "fano_flags": [], "verdict": "CAP-ONLY"})
    for b in bound:
        if not any(abs(b["e"] - r.get("fano_e", 1e9)) <= a.de for r in rows):
            rows.append({"cap_e": b["e"], "cap_w": b["w"], "fano_flags": [],
                         "verdict": "bound in CAP; no Fano fragment"})
    rows.sort(key=lambda r: r.get("fano_e", r.get("cap_e")))

    def num(x, fmt):
        return format(x, fmt) if x is not None else "-"

    print(f"vacancy orbital {fd.get('vacancy')}; Fano order {fd.get('order')} scheme {fd.get('scheme')}; "
          f"{len(caps)} CAP run(s), boxes " + ", ".join(
              "[" + " ".join(f"{x:.2f}" for x in d['cap_box_bohr']) + "]" for d, _, _ in caps))
    print(f"{'Fano E':>9} {'w':>6} {'Gamma':>9} {'+/-':>7} | {'CAP E':>9} {'w':>6} {'Gamma':>9} {'+/-':>7} | verdict")
    for r in rows:
        print(f"{num(r.get('fano_e'), '9.4f'):>9} {num(r.get('fano_w'), '6.3f'):>6} "
              f"{num(r.get('fano_g'), '9.3f'):>9} {num(r.get('fano_sig'), '7.3f'):>7} | "
              f"{num(r.get('cap_e'), '9.4f'):>9} {num(r.get('cap_w'), '6.3f'):>6} "
              f"{num(r.get('cap_g'), '9.3f'):>9} {num(r.get('cap_sig'), '7.3f'):>7} | "
              f"{r['verdict']}" + (f"  [{','.join(r['fano_flags'])}]" if r["fano_flags"] else ""))
        if len(r.get("cap_members") or []) > 1:
            for e, w, g, sg in r["cap_members"]:
                print(f"{'':>34} |   {e:9.4f} {w:6.3f} {g:9.3f} {num(sg, '7.3f'):>7} |   (pole of the cluster)")
    print("energies in eV, widths in meV")

    def wmean(key_g, key_w, ok):
        s = [(r[key_w], r[key_g]) for r in rows if ok(r)]
        w = sum(x for x, _ in s)
        return (sum(x * y for x, y in s) / w, w) if w else (None, 0.0)

    fm, fw = wmean("fano_g", "fano_w", lambda r: r.get("fano_g") is not None)
    cm, cw = wmean("cap_g", "cap_w", lambda r: r.get("cap_g") is not None)
    am, aw = wmean("fano_g", "fano_w", lambda r: r["verdict"] == "agree")
    print(f"weight-averaged width: Fano {num(fm, '.3f')} meV over {fw:.3f}; CAP {num(cm, '.3f')} meV over {cw:.3f}; "
          f"agreeing states only (Fano) {num(am, '.3f')} meV over {aw:.3f}")
    bad = [r for r in rows if r["verdict"].startswith(("DISAGREE", "FANO-ONLY", "CAP-ONLY"))]
    print(f"{len(bad)} state(s) need attention" if bad else "no reliable state disagrees")
    if a.json:
        json.dump({"rows": rows, "fano_mean_mev": fm, "fano_weight": fw, "cap_mean_mev": cm,
                   "cap_weight": cw, "agree_mean_mev": am, "agree_weight": aw}, open(a.json, "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
