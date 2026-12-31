#!/usr/bin/env python3
"""
ehk_scci_hepdata_check.py  (V2.2-b)
Squelette de confrontation EHK-SCCI V2.2 <-> tables HEPData (CSV / YAML).
Statut par defaut : Gate 0 (diagnostic ; ne pas conclure a validation).

Corrections par rapport a la version precedente :
  1. p est de signe libre dans M1 (--pmin / --pmax, defaut -5 / 5).
  2. H9 : la pente lineaire de ln Y(0) contre y_b n'egale alpha que sous M0 ;
     sous M1 on compare alpha_shape a alpha_0 = alpha(sqrt(s_0)) ajuste.
  3. test_h9 renomme h9_consistency (evite la collecte par pytest).
  4. Demo synthetique : donnees generees depuis un modele connu (test de
     logique uniquement), sans valeurs qui imitent des mesures reelles.
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit, least_squares

try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None

M_NUCLEON_GEV = 0.938


@dataclass
class RapiditySpectrum:
    label: str
    sqrts_gev: float
    y_abs: np.ndarray
    val: np.ndarray
    err: np.ndarray


@dataclass
class MidrapiditySeries:
    sqrts_gev: np.ndarray
    val: np.ndarray
    err: np.ndarray


def beam_rapidity(sqrts_gev, m_n: float = M_NUCLEON_GEV) -> np.ndarray:
    ratio = np.asarray(sqrts_gev, dtype=float) / (2.0 * m_n)
    if np.any(ratio < 1.0):
        raise ValueError("sqrt(s_NN) / (2 * m_N) doit etre >= 1 pour arccosh.")
    return np.arccosh(ratio)


def _parse_err_token(token: str) -> float:
    s = token.strip()
    if not s:
        return np.nan
    if "," in s:
        parts = [p.strip() for p in s.split(",")]
        vals = [abs(float(p.lstrip("+-"))) for p in parts if p]
        return float(np.mean(vals)) if vals else np.nan
    return abs(float(s.lstrip("+-")))


def load_hepdata_csv(path: Path, y_col="y", val_col="dN/dy", err_col="stat+sys",
                     abs_y: bool = True):
    ys, vals, errs = [], [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        lines = (ln for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
        for row in csv.DictReader(lines):
            try:
                y = float(row[y_col]); v = float(row[val_col]); e = _parse_err_token(row[err_col])
            except (KeyError, ValueError):
                continue
            if math.isfinite(y) and math.isfinite(v) and math.isfinite(e) and e > 0:
                ys.append(abs(y) if abs_y else y); vals.append(v); errs.append(e)
    if not ys:
        raise ValueError(f"Aucune ligne valide dans {path} (colonnes {y_col}, {val_col}, {err_col}).")
    return np.asarray(ys), np.asarray(vals), np.asarray(errs)


def load_hepdata_yaml_data_table(path: Path, var_index: int = 0):
    if yaml is None:
        raise RuntimeError("PyYAML absent ; utilisez le CSV ou installez pyyaml.")
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    indep = doc["independent_variables"][0]["values"]
    dep_vals = doc["dependent_variables"][var_index]["values"]
    xs, ys, es = [], [], []
    for x_item, d_item in zip(indep, dep_vals):
        x = float(x_item["value"]) if "value" in x_item else 0.5 * (float(x_item["low"]) + float(x_item["high"]))
        val = d_item.get("value")
        if val is None or val == "-":
            continue
        v = float(val)
        sigma_sq = 0.0
        for err in d_item.get("errors", []):
            if "symerror" in err:
                sigma_sq += float(err["symerror"]) ** 2
            elif "asymerror" in err:
                plus = abs(float(err["asymerror"]["plus"])); minus = abs(float(err["asymerror"]["minus"]))
                sigma_sq += (0.5 * (plus + minus)) ** 2
        e = math.sqrt(sigma_sq) if sigma_sq > 0 else np.nan
        if math.isfinite(v) and math.isfinite(e) and e > 0:
            xs.append(x); ys.append(v); es.append(e)
    return np.asarray(xs), np.asarray(ys), np.asarray(es)


def fit_shape_v22(spec: RapiditySpectrum, sigma_th_rel: float = 0.0):
    """dN/dy = A exp(-alpha_shape (y_b - |y|)). Retourne (A, err_A, alpha, err_alpha)."""
    yb = float(beam_rapidity(spec.sqrts_gev))
    sigma_tot = np.sqrt(spec.err ** 2 + (sigma_th_rel * spec.val) ** 2)

    def model(y_abs, log_a, alpha):
        return np.exp(log_a) * np.exp(-alpha * (yb - y_abs))

    p0 = [math.log(max(float(np.max(spec.val)), 1e-3)), 0.4]
    popt, pcov = curve_fit(model, spec.y_abs, spec.val, p0=p0, sigma=sigma_tot,
                           absolute_sigma=True, bounds=([-20.0, 0.0], [20.0, 10.0]))
    a_val = math.exp(popt[0])
    return a_val, a_val * math.sqrt(pcov[0, 0]), float(popt[1]), math.sqrt(pcov[1, 1])


def fit_energy_ln_y0(series: MidrapiditySeries, sigma_th_ln: float = 0.0):
    """ln Y(0) = b0 - alpha_slope*y_b (moindres carres ponderes).
    NB : alpha_slope = alpha seulement sous M0 (voir correction 2)."""
    yb = beam_rapidity(series.sqrts_gev)
    ln_y = np.log(series.val)
    sig = np.sqrt((series.err / series.val) ** 2 + sigma_th_ln ** 2)
    w = 1.0 / sig ** 2
    X = np.column_stack([np.ones_like(yb), yb])
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    b = cov @ (XtW @ ln_y)
    return float(b[0]), math.sqrt(cov[0, 0]), float(-b[1]), math.sqrt(cov[1, 1])


def combine_net_series(path: Path, rho: float = 0.0) -> MidrapiditySeries:
    """Lit un CSV (sqrts,p,p_err,pbar,pbar_err) et forme Y0 = p - pbar.
    err = sqrt(sp^2 + spb^2 - 2 rho sp spb) ; rho in [0,1] encadre la correlation
    des systematiques (rho=0 : independantes ; rho=1 : parfaitement correlees)."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho doit etre dans [0, 1].")
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        lines = (ln for ln in f if ln.strip() and not ln.lstrip().startswith("#"))
        for r in csv.DictReader(lines):
            rows.append([float(r[k]) for k in ("sqrts", "p", "p_err", "pbar", "pbar_err")])
    a = np.asarray(rows)
    net = a[:, 1] - a[:, 3]
    var = a[:, 2] ** 2 + a[:, 4] ** 2 - 2.0 * rho * a[:, 2] * a[:, 4]
    if np.any(net <= 0) or np.any(var <= 0):
        raise ValueError("Y0 <= 0 ou variance <= 0 : verifier les colonnes.")
    return MidrapiditySeries(a[:, 0], net, np.sqrt(var))


def h9_consistency(alpha_shape: float, err_shape: float, alpha_ref: float, err_ref: float):
    """H9 : compatibilite de alpha_shape avec alpha_ref (z, p bilatere normale)."""
    sigma = math.sqrt(err_shape ** 2 + err_ref ** 2)
    z = (alpha_shape - alpha_ref) / sigma if sigma > 0 else float("nan")
    p_val = math.erfc(abs(z) / math.sqrt(2.0)) if math.isfinite(z) else float("nan")
    return z, p_val


def fit_m0_m1_energy(series: MidrapiditySeries, s0_gev: float, pmin: float = -5.0,
                     pmax: float = 5.0, sigma_th_ln: float = 0.0) -> dict:
    """M0 (p=0) vs M1 (p libre dans [pmin, pmax]) sur
    ln Y(0) = ln A - alpha(s) y_b,  alpha(s) = alpha_0 (y_b/y_b0)^(-p/2).
    Les incertitudes viennent de (J^T J)^-1 : approximation gaussienne locale."""
    yb = beam_rapidity(series.sqrts_gev)
    yb0 = float(beam_rapidity(s0_gev))
    ln_y = np.log(series.val)
    sig = np.sqrt((series.err / series.val) ** 2 + sigma_th_ln ** 2)
    n = len(yb)

    def r0(t):
        return (ln_y - (t[0] - t[1] * yb)) / sig

    def r1(t):
        al = t[1] * (yb / yb0) ** (-0.5 * t[2])
        return (ln_y - (t[0] - al * yb)) / sig

    f0 = least_squares(r0, [2.0, 0.5], bounds=([-50, 0.0], [50, 10.0]))
    f1 = least_squares(r1, [2.0, 0.5, 0.0], bounds=([-50, 0.0, pmin], [50, 10.0, pmax]))

    def r2(t):  # M2 : p = 2 fixe (alpha ~ 1/y_b)
        al = t[1] * (yb / yb0) ** (-1.0)
        return (ln_y - (t[0] - al * yb)) / sig

    f2 = least_squares(r2, [2.0, 0.5], bounds=([-50, 0.0], [50, 10.0]))

    def covm(fit):
        try:
            return np.linalg.inv(fit.jac.T @ fit.jac)
        except np.linalg.LinAlgError:
            return np.full((len(fit.x), len(fit.x)), np.nan)

    def errs(fit):
        return np.sqrt(np.diag(covm(fit)))

    chi2_0, chi2_1 = float(np.sum(f0.fun ** 2)), float(np.sum(f1.fun ** 2))
    bic0 = chi2_0 + 2 * math.log(n)
    bic1 = chi2_1 + 3 * math.log(n)
    chi2_2 = float(np.sum(f2.fun ** 2))
    bic2 = chi2_2 + 2 * math.log(n)
    return {
        "chi2_m2": chi2_2, "bic_m2": bic2, "delta_bic_m2_minus_m0": bic2 - bic0,
        "n": n, "chi2_m0": chi2_0, "chi2_m1": chi2_1,
        "bic_m0": bic0, "bic_m1": bic1, "delta_bic_m1_minus_m0": bic1 - bic0,
        "m0": f0.x, "m0_err": errs(f0), "m0_cov": covm(f0),
        "m1": f1.x, "m1_err": errs(f1), "m1_cov": covm(f1), "s0": s0_gev,
        "p_at_bound": bool(np.isclose(f1.x[2], pmin) or np.isclose(f1.x[2], pmax)),
    }


def extrapolate_y0(res: dict, sqrts_target: float, model: str = "M0"):
    """Extrapolation de Y(0) a sqrts_target depuis un ajustement M0 ou M1.
    Methode delta sur ln Y ; retourne (Y, err_haut, err_bas) via exp(mu +/- s)."""
    ybt = float(beam_rapidity(sqrts_target))
    if model == "M0":
        t, cov = res["m0"], res["m0_cov"]
        g = np.array([1.0, -ybt])
        mu = t[0] - t[1] * ybt
    else:
        yb0 = float(beam_rapidity(res["s0"]))
        t, cov = res["m1"], res["m1_cov"]

        def f(v):
            return v[0] - v[1] * (ybt / yb0) ** (-0.5 * v[2]) * ybt

        mu = f(t)
        g = np.array([(f(t + h) - f(t - h)) / (2e-6) for h in np.eye(3) * 1e-6])
    s = math.sqrt(float(g @ cov @ g))
    y = math.exp(mu)
    return y, math.exp(mu + s) - y, y - math.exp(mu - s)


def alpha_at(res: dict, sqrts: float):
    """alpha(sqrts) sous M1 et son incertitude (delta) ; sert a H9 a l'energie de la forme."""
    yb0 = float(beam_rapidity(res["s0"]))
    ybs = float(beam_rapidity(sqrts))
    a0, p = res["m1"][1], res["m1"][2]
    fac = (ybs / yb0) ** (-0.5 * p)
    g = np.array([0.0, fac, -0.5 * math.log(ybs / yb0) * a0 * fac])
    c = res["m1_cov"]
    return a0 * fac, math.sqrt(float(g @ c @ g))


def demo_synthetic_run() -> None:
    """Test de logique : donnees generees depuis un modele connu (M0, alpha=0.45).
    SYNTHETIQUE : aucune valeur ne represente une mesure."""
    rng = np.random.default_rng(42)
    alpha_true, a_true, s0 = 0.45, 3.0, 200.0
    energies = np.array([7.7, 11.5, 19.6, 27.0, 39.0, 62.4, 200.0])
    yb = beam_rapidity(energies)
    y0_true = a_true * np.exp(-alpha_true * yb)
    y0_err = 0.05 * y0_true
    series = MidrapiditySeries(energies, rng.normal(y0_true, y0_err), y0_err)

    yb0 = float(beam_rapidity(s0))
    y_abs = np.array([0.25, 0.75, 1.5, 2.5, 3.2])
    shape_true = a_true * np.exp(-alpha_true * (yb0 - y_abs))
    shape_err = 0.05 * shape_true
    spec = RapiditySpectrum("SYNTH 200 GeV", s0, y_abs, rng.normal(shape_true, shape_err), shape_err)

    _, _, a_s, e_s = fit_shape_v22(spec)
    _, _, slope, e_slope = fit_energy_ln_y0(series)
    res = fit_m0_m1_energy(series, s0)
    z0, p0 = h9_consistency(a_s, e_s, slope, e_slope)
    z1, p1 = h9_consistency(a_s, e_s, res["m1"][1], res["m1_err"][1])
    print("[GATE 0 - TEST DE LOGIQUE SYNTHETIQUE : aucune valeur physique]")
    print(f"verite : alpha={alpha_true}, p=0")
    print(f"alpha_shape      = {a_s:.3f} +/- {e_s:.3f}")
    print(f"pente en energie = {slope:.3f} +/- {e_slope:.3f}  (H9 sous M0 : z={z0:.2f}, p={p0:.3g})")
    print(f"M1 : alpha_0={res['m1'][1]:.3f} +/- {res['m1_err'][1]:.3f}, p={res['m1'][2]:.3f} +/- {res['m1_err'][2]:.3f}")
    print(f"H9 sous M1 (alpha_shape vs alpha_0) : z={z1:.2f}, p={p1:.3g}")
    print(f"Delta_BIC(M1-M0) = {res['delta_bic_m1_minus_m0']:.2f}  (< 0 favorise M1)")


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Confrontation EHK-SCCI V2.2 sur tables HEPData.")
    ap.add_argument("--demo", action="store_true", help="Test de logique synthetique.")
    ap.add_argument("--shape-csv", type=Path)
    ap.add_argument("--shape-yaml", type=Path)
    ap.add_argument("--shape-sqrts", type=float, default=200.0)
    ap.add_argument("--y0-csv", type=Path, help="CSV colonnes sqrts,Y0,err.")
    ap.add_argument("--pp-csv", type=Path, help="CSV sqrts,p,p_err,pbar,pbar_err (Y0 = p - pbar).")
    ap.add_argument("--rho", type=float, default=0.0, help="correlation p/pbar dans [0,1].")
    ap.add_argument("--s0", type=float, default=200.0)
    ap.add_argument("--extrap-sqrts", type=float, default=None, help="energie d'extrapolation de Y(0).")
    ap.add_argument("--pmin", type=float, default=-5.0)
    ap.add_argument("--pmax", type=float, default=5.0)
    ap.add_argument("--sigma-th-rel", type=float, default=0.0)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.demo or (args.shape_csv is None and args.shape_yaml is None and args.y0_csv is None
                         and args.pp_csv is None):
        demo_synthetic_run()
        return 0

    a_s = e_s = None
    if args.shape_yaml is not None:
        y, v, e = load_hepdata_yaml_data_table(args.shape_yaml)
        spec = RapiditySpectrum(args.shape_yaml.name, args.shape_sqrts, np.abs(y), v, e)
    elif args.shape_csv is not None:
        y, v, e = load_hepdata_csv(args.shape_csv)
        spec = RapiditySpectrum(args.shape_csv.name, args.shape_sqrts, y, v, e)
    else:
        spec = None
    if spec is not None:
        a_val, err_a, a_s, e_s = fit_shape_v22(spec, args.sigma_th_rel)
        print(f"Forme ({spec.label}): A={a_val:.3f}+/-{err_a:.3f}, alpha_shape={a_s:.3f}+/-{e_s:.3f}")

    if args.y0_csv is not None or args.pp_csv is not None:
        if args.pp_csv is not None:
            series = combine_net_series(args.pp_csv, args.rho)
        else:
            s, y0, y0e = load_hepdata_csv(args.y0_csv, y_col="sqrts", val_col="Y0", err_col="err", abs_y=False)
            series = MidrapiditySeries(s, y0, y0e)
        _, _, slope, e_slope = fit_energy_ln_y0(series, args.sigma_th_rel)
        res = fit_m0_m1_energy(series, args.s0, args.pmin, args.pmax, args.sigma_th_rel)
        print(f"M0 : alpha={res['m0'][1]:.3f} +/- {res['m0_err'][1]:.3f} ; chi2={res['chi2_m0']:.2f}")
        print(f"M1 : alpha_0={res['m1'][1]:.3f}, p={res['m1'][2]:.3f} +/- {res['m1_err'][2]:.3f} ; chi2={res['chi2_m1']:.2f}")
        if res["p_at_bound"]:
            print("ATTENTION : p est a une borne ; elargir --pmin/--pmax.")
        print(f"Delta_BIC(M1-M0) = {res['delta_bic_m1_minus_m0']:.2f}  (< 0 favorise M1)")
        print(f"M2 (p=2) : chi2={res['chi2_m2']:.2f}, Delta_BIC(M2-M0) = {res['delta_bic_m2_minus_m0']:.2f}")
        if a_s is not None:
            z0, p0 = h9_consistency(a_s, e_s, slope, e_slope)
            a1, e1 = alpha_at(res, args.shape_sqrts)
            z1, p1 = h9_consistency(a_s, e_s, a1, e1)
            print(f"H9 sous M0 : z={z0:.2f}, p={p0:.3g}")
            print(f"H9 sous M1 (alpha a {args.shape_sqrts:g} GeV = {a1:.3f}+/-{e1:.3f}) : z={z1:.2f}, p={p1:.3g}")
        if args.extrap_sqrts is not None:
            for mod in ("M0", "M1"):
                y, up, dn = extrapolate_y0(res, args.extrap_sqrts, mod)
                print(f"Extrapolation {mod} a {args.extrap_sqrts:g} GeV : Y(0) = {y:.2f} (+{up:.2f}/-{dn:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
