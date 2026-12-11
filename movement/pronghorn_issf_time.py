"""Seasonal iSSF for pronghorn: issf_linear_time, extended to predict direction.

MoveBench's ``issf_linear_time`` is ``LinearStepSelect(include_time=True)``:
log w = habitat + movement [l, log l, cos(turn)] + movement x habitat
        + time x habitat + time x movement,
with time = [sin, cos](day of year) and [sin, cos](start hour). Day-of-year
terms let habitat selection, step length and directional persistence change
with season. Its only angle term, cos(turn), sets how persistent movement is
(the von Mises concentration) but not which way the animal goes.

To predict the angle as well as the step length, ``issf_time_angle`` adds
    sin(turn)            left/right bias -> mean turning angle
    cos(h), sin(h)       compass heading h (north, east components) ->
                         a preferred travel direction
with the same habitat and time interactions, so the preferred direction can
change through the year (migration).

Models, all fitted by exact conditional-logistic maximum likelihood on the
1-day training steps (Nov 2019 - Nov 2020) and tested on the next year:
    kernel           MoveBench's tentative kernel alone
    issf_int         previous model (no time) = issf_linear without time
    issf_linear_time MoveBench issf_linear_time structure
    issf_time_angle  issf_linear_time + sin(turn), cos(h), sin(h)

Forecast scores (lower is better), from the predictive distribution over the
100 candidate endpoints:
    energy score 2D   MoveBench evaluator, metres
    CRPS step length  1-D energy score of the step length, metres
    ES turning angle  energy score with circular distance, radians
    ES heading        energy score with circular distance, radians

Usage:
    export MOVEBENCH_DATA_ROOT=/path/to/data
    python movement/pronghorn_issf_time.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle  # noqa: E402,F401
import matplotlib.pyplot as plt  # noqa: E402

from movebench import Study  # noqa: E402
from movebench.geometry import LOCAL_GEOMETRY  # noqa: E402
from movebench.models.ssf import LinearStepSelect  # noqa: E402

STUDY_ID = "aikens2024_pronghorn"
TIMESCALE = "1d"
LAYERS = ["ndvi", "ndsi", "dem", "slope", "dist_water", "hii"]
SPLITS = ["train", "test_temporal", "test_individual"]
MOVE_NAMES = ["l", "log_l", "cos_turn", "sin_turn", "cos_head", "sin_head"]
TIME_NAMES = ["sin_doy", "cos_doy", "sin_hour", "cos_hour"]
RIDGE = 1e-4
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results")
FIG = os.path.join(os.path.dirname(HERE), "figures", "pronghorn_issf_time_1d.png")

C = {"kernel": "#9c9c9c", "issf_int": "#257de0", "issf_linear_time": "#f47230",
     "issf_time_angle": "#008a17", "observed": "#191919"}
NICE = {"kernel": "movement kernel", "issf_int": "iSSF (no time)",
        "issf_linear_time": "issf_linear_time",
        "issf_time_angle": "issf_linear_time + angle"}
LABEL = {"ndvi": "NDVI", "ndsi": "NDSI (snow)", "elevation": "elevation",
         "slope": "slope", "dist_water": "dist. to water", "hii": "human impact"}
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


def wrap(a):
    return np.angle(np.exp(1j * a))


# ---------------------------------------------------------------------------
def load_split(study, split):
    loader = study.step_candidate_loader(TIMESCALE, layers=LAYERS, split=split,
                                         batch_size=4096, shuffle=False,
                                         include_time=True)
    keys = ["env", "valid", "move", "time", "candidate_xy_m", "truth_xy_m",
            "point_id_start", "step_length_m", "turn_angle_rad",
            "start_bearing_rad", "timestamp_ns"]
    parts = {k: [] for k in keys}
    for b in loader:
        for k in keys:
            parts[k].append(b[k])
    d = {k: torch.cat(v) for k, v in parts.items()}
    bad = ~d["valid"] | ~torch.isfinite(d["env"])
    d["env"] = torch.where(bad, torch.zeros_like(d["env"]), d["env"])
    xy = d["candidate_xy_m"].double()
    d["heading"] = torch.atan2(xy[..., 0], xy[..., 1])          # compass, from north
    d["band_ids"] = list(loader.dataset.band_ids)
    d["move_stats"] = dict(loader.dataset._movement_stats)
    return d


def short_name(band_id):
    layer = band_id.split(".")[0]
    return {"landsat_ndvi": "ndvi", "landsat_ndsi": "ndsi", "dem": "elevation"}.get(layer, layer)


def build_move(d, ang_stats):
    """[B, 6, P]: MoveBench's standardized l, log l, cos(turn), then the three
    new angle features standardized with training statistics."""
    ta, h = d["turn_angle_rad"].double(), d["heading"]
    new = torch.stack([torch.sin(ta), torch.cos(h), torch.sin(h)], 1)
    mu = torch.tensor(ang_stats["mean"], dtype=torch.float64).view(1, 3, 1)
    sd = torch.tensor(ang_stats["std"], dtype=torch.float64).view(1, 3, 1)
    return torch.cat([d["move"].double(), (new - mu) / sd], 1)


# ---------------------------------------------------------------------------
class Spec:
    def __init__(self, name, move_idx, inter, time):
        self.name, self.move_idx, self.inter, self.time = name, list(move_idx), inter, time


SPECS = [Spec("kernel", [], False, False),
         Spec("issf_int", [0, 1, 2], True, False),
         Spec("issf_linear_time", [0, 1, 2], True, True),
         Spec("issf_time_angle", [0, 1, 2, 3, 4, 5], True, True)]


def n_params(spec, c):
    if spec.name == "kernel":
        return 0
    k = len(spec.move_idx)
    return c + k + spec.inter * k * c + spec.time * (4 * c + 4 * k)


def unpack(theta, spec, c):
    k = len(spec.move_idx)
    i = 0
    z = lambda *s: torch.zeros(*s, dtype=theta.dtype)
    we, wm, wme, wte, wtm = z(c), z(k), z(k, c), z(4, c), z(4, k)
    if spec.name == "kernel":
        return we, wm, wme, wte, wtm
    we = theta[i:i + c]; i += c
    wm = theta[i:i + k]; i += k
    if spec.inter:
        wme = theta[i:i + k * c].reshape(k, c); i += k * c
    if spec.time:
        wte = theta[i:i + 4 * c].reshape(4, c); i += 4 * c
        wtm = theta[i:i + 4 * k].reshape(4, k); i += 4 * k
    return we, wm, wme, wte, wtm


def logits_fn(theta, spec, env, move6, time):
    c = env.shape[1]
    move = move6[:, spec.move_idx, :]
    we, wm, wme, wte, wtm = unpack(theta, spec, c)
    out = torch.einsum("e,bep->bp", we, env) + torch.einsum("m,bmp->bp", wm, move)
    out = out + torch.einsum("me,bmp,bep->bp", wme, move, env)
    out = out + torch.einsum("te,bt,bep->bp", wte, time, env)
    out = out + torch.einsum("tm,bt,bmp->bp", wtm, time, move)
    return out


def nll_sum(theta, spec, X):
    lg = logits_fn(theta, spec, *X)
    return -(lg[:, -1] - torch.logsumexp(lg, 1)).sum()


def fit(spec, X):
    n, c = X[0].shape[0], X[0].shape[1]
    p = n_params(spec, c)
    if p == 0:
        return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)
    theta = torch.zeros(p, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=1, max_iter=1000, tolerance_grad=1e-10,
                            tolerance_change=1e-13, history_size=100,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nll_sum(theta, spec, X) / n + RIDGE * (theta ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    theta = theta.detach()
    H = torch.autograd.functional.hessian(lambda t: nll_sum(t, spec, X), theta)
    se = torch.sqrt(torch.clamp(torch.diag(torch.linalg.inv(H)), min=0))
    return theta, se


def check_against_movebench(theta, spec, X):
    """issf_linear_time coefficients reproduce LinearStepSelect(include_time=True)."""
    env, move6, time = X
    c = env.shape[1]
    we, wm, wme, wte, wtm = unpack(theta.float(), spec, c)
    m = LinearStepSelect(c_env=c, include_time=True)
    with torch.no_grad():
        m.w_env.copy_(we); m.w_move.copy_(wm); m.w_move_env.copy_(wme)
        m.w_time_env.copy_(wte); m.w_time_move.copy_(wtm)
        m.w_time.zero_(); m.bias.zero_()
        lg = m({"env": env.float(), "move": move6[:, :3].float(), "time": time.float()}).double()
    ref = logits_fn(theta, spec, *X)
    err = ((lg - lg[:, :1]) - (ref - ref[:, :1])).abs().max().item()
    assert err < 1e-2, err
    return err


# ---------------------------------------------------------------------------
def energy_1d(samples, probs, obs, dist, chunk=2048):
    """Energy score of a discrete distribution, per step: E d(X,y) - 1/2 E d(X,X')."""
    out = np.empty(len(obs))
    for s in range(0, len(obs), chunk):
        x, p, y = samples[s:s + chunk], probs[s:s + chunk], obs[s:s + chunk]
        t1 = (p * dist(x, y[:, None])).sum(1)
        t2 = np.einsum("bi,bij,bj->b", p, dist(x[:, :, None], x[:, None, :]), p)
        out[s:s + chunk] = t1 - 0.5 * t2
    return out


lin = lambda a, b: np.abs(a - b)
circ = lambda a, b: np.abs(wrap(a - b))


# ---------------------------------------------------------------------------
def seasonal_coefs(theta, spec, c, doy):
    """Effective standardized coefficients over the year (hour terms averaged
    out, mean habitat). Returns env [D, C] and move [D, K]."""
    we, wm, _, wte, wtm = unpack(theta, spec, c)
    t = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1)
    env = we.numpy()[None] + t @ wte.numpy()[:2]
    move = wm.numpy()[None] + t @ wtm.numpy()[:2]
    return env, move


def movement_from(move_std, idx, st, ang, k0, s0, kappa0, mu0):
    """Avgar et al. (2016) update of the tentative kernel; adds the turning
    angle mean (sin term) and the heading preference."""
    full = np.zeros((move_std.shape[0], 6))
    full[:, idx] = move_std
    b_l = full[:, 0] / st["sl_std"]
    b_logl = full[:, 1] / st["log_sl_std"]
    b_cos = full[:, 2] / st["cos_ta_std"]
    b_sin = full[:, 3] / ang["std"][0]
    b_ch, b_sh = full[:, 4] / ang["std"][1], full[:, 5] / ang["std"][2]
    k = k0 + b_logl
    s = 1.0 / (1.0 / s0 - b_l)
    z = kappa0 * np.exp(1j * mu0) + b_cos + 1j * b_sin
    return pd.DataFrame(dict(shape=k, scale=s, mean_step_m=k * s,
                             turn_kappa=np.abs(z), turn_mu_deg=np.degrees(np.angle(z)),
                             head_strength=np.hypot(b_ch, b_sh),
                             head_dir_deg=np.degrees(np.arctan2(b_sh, b_ch)) % 360))


# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    os.makedirs(OUT_DIR, exist_ok=True)
    study = Study(STUDY_ID, release="1.0.0")
    man = json.load(open(os.path.join(study.study_dir, "manifest.json")))
    samp = man["preparation"][TIMESCALE]["sampler"]
    k0, _, s0 = samp["gamma"]["params"]
    kappa0, mu0, _ = samp["vonmises"]["params"]

    data = {s: load_split(study, s) for s in SPLITS}
    tr = data["train"]
    names = [short_name(b) for b in tr["band_ids"]]
    c = len(names)
    ta, h = tr["turn_angle_rad"].double(), tr["heading"]
    new = torch.stack([torch.sin(ta), torch.cos(h), torch.sin(h)], 1)
    ang = dict(mean=new.mean((0, 2)).tolist(), std=new.std((0, 2)).tolist())
    X = {s: (data[s]["env"].double(), build_move(data[s], ang), data[s]["time"].double())
         for s in SPLITS}
    print(f"{STUDY_ID}, {TIMESCALE}: train {len(tr['env'])}, test_temporal "
          f"{len(data['test_temporal']['env'])}, test_individual "
          f"{len(data['test_individual']['env'])} steps x 101 points")

    fits = {}
    for spec in SPECS:
        theta, se = fit(spec, X["train"])
        fits[spec.name] = (spec, theta, se)
        print(f"  fitted {spec.name:17s} {n_params(spec, c):3d} parameters, train NLL "
              f"{nll_sum(theta, spec, X['train']).item() / len(tr['env']):.4f}")
    err = check_against_movebench(fits["issf_linear_time"][1], fits["issf_linear_time"][0], X["test_temporal"])
    print(f"  issf_linear_time matches movebench LinearStepSelect(include_time=True): max |Δlogit| = {err:.1e}")

    # likelihood-ratio tests of the added terms (training data)
    def ll(m):
        spec, theta, _ = fits[m]
        return -nll_sum(theta, spec, X["train"]).item()
    from scipy import stats
    lrt = []
    for a, b in [("issf_int", "issf_linear_time"), ("issf_linear_time", "issf_time_angle")]:
        df = n_params(fits[b][0], c) - n_params(fits[a][0], c)
        G = 2 * (ll(b) - ll(a))
        lrt.append(dict(null=a, alt=b, df=df, G=G, p=stats.chi2.sf(G, df)))
    lrt = pd.DataFrame(lrt)
    print("\nLikelihood-ratio tests (train)"); print(lrt.to_string(index=False))

    # coefficient table
    rows = []
    for mname in ["issf_linear_time", "issf_time_angle"]:
        spec, theta, se = fits[mname]
        mv = [MOVE_NAMES[i] for i in spec.move_idx]
        labs = ([f"env:{n}" for n in names] + [f"move:{m}" for m in mv]
                + [f"{m}x{n}" for m in mv for n in names]
                + [f"{t}x{n}" for t in TIME_NAMES for n in names]
                + [f"{t}x{m}" for t in TIME_NAMES for m in mv])
        for lab, b, e in zip(labs, theta.numpy(), se.numpy()):
            rows.append(dict(model=mname, term=lab, coef=b, se=e, z=b / e if e > 0 else np.nan))
    coef = pd.DataFrame(rows)
    coef.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_time_1d_coefficients.csv"), index=False)

    # seasonal curves
    doy = np.arange(1, 366)
    spec, theta, _ = fits["issf_time_angle"]
    env_s, move_s = seasonal_coefs(theta, spec, c, doy)
    mov_s = movement_from(move_s, spec.move_idx, tr["move_stats"], ang, k0, s0, kappa0, mu0)
    seas = pd.concat([pd.DataFrame({"doy": doy}),
                      pd.DataFrame(env_s, columns=[f"beta_{n}" for n in names]), mov_s], axis=1)
    seas.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_time_1d_seasonal.csv"), index=False)
    print("\nSeasonal selection-free movement (issf_time_angle, mean habitat; 1st of month)")
    first = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    show = seas.iloc[[d - 1 for d in first]][["doy", "mean_step_m", "turn_kappa", "turn_mu_deg",
                                               "head_strength", "head_dir_deg"]]
    show.insert(0, "month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    print(show.round(3).to_string(index=False))

    # ---- forecasts ------------------------------------------------------------
    ev, probs_all = [], {}
    for s in SPLITS[1:]:
        d = data[s]
        sl = d["step_length_m"].double().numpy()
        tt = d["turn_angle_rad"].double().numpy()
        hh = d["heading"].numpy()
        for mname, (spec, theta, _) in fits.items():
            lg = logits_fn(theta, spec, *X[s])
            nll = float(-(lg[:, -1] - torch.logsumexp(lg, 1)).mean())
            P = torch.softmax(lg[:, :-1], 1).numpy()
            probs_all[(s, mname)] = P
            pred = dict(prediction_kind="discrete", geometry=LOCAL_GEOMETRY,
                        point_id_start=d["point_id_start"],
                        coords_m=d["candidate_xy_m"][:, :-1].float(),
                        probs=torch.from_numpy(P).float())
            _, met = study.evaluate(pred, timescale=TIMESCALE, split=s)
            ev.append(dict(split=s, model=mname, nll_101=nll,
                           energy_2d_m=met["energy_score"],
                           crps_step_m=energy_1d(sl[:, :-1], P, sl[:, -1], lin).mean(),
                           # heading = previous heading + turning angle, a constant shift
                           # per step, so circular distances (and this score) are the same
                           # for turning angle and compass heading
                           es_direction_rad=energy_1d(hh[:, :-1], P, hh[:, -1], circ).mean()))
    ev = pd.DataFrame(ev)
    ev.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_time_1d_forecasts.csv"), index=False)
    print("\nOne-day forecasts (lower is better)")
    print(ev.round(4).to_string(index=False))
    base = ev[ev.model == "kernel"].set_index("split")
    print("\n% improvement over the movement kernel")
    impr = ev[ev.model != "kernel"].copy()
    for col in ["energy_2d_m", "crps_step_m", "es_direction_rad"]:
        impr[col] = 100 * (1 - impr[col].values / base.loc[impr.split, col].values)
    print(impr[["split", "model", "energy_2d_m", "crps_step_m",
                "es_direction_rad"]].round(2).to_string(index=False))
    impr.to_csv(os.path.join(OUT_DIR, "pronghorn_issf_time_1d_improvement.csv"), index=False)

    make_figure(seas, names, impr, data, probs_all, doy)
    print(f"\nwrote {FIG} and CSVs in {OUT_DIR}")


# ---------------------------------------------------------------------------
def make_figure(seas, names, impr, data, probs_all, doy):
    fig = plt.figure(figsize=(21, 13))
    gs = fig.add_gridspec(2, 3)
    month_ticks = [1, 60, 121, 182, 244, 305]
    month_labs = ["Jan", "Mar", "May", "Jul", "Sep", "Nov"]

    # (a) seasonal habitat selection
    a = fig.add_subplot(gs[0, 0])
    for i, n in enumerate(names):
        a.plot(doy, seas[f"beta_{n}"], color=CAT[i], lw=2, label=LABEL.get(n, n))
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(month_ticks); a.set_xticklabels(month_labs)
    a.set_ylabel("selection (log-RSS per SD)")
    a.set_title("(a) habitat selection through the year")
    a.legend(fontsize=7, ncol=2, loc="upper left")

    # (b) seasonal step length
    a = fig.add_subplot(gs[0, 1])
    a.plot(doy, seas["mean_step_m"] / 1000, color=C["issf_time_angle"], lw=2)
    a.set_xticks(month_ticks); a.set_xticklabels(month_labs)
    a.set_ylabel("mean daily step (km)")
    a.set_title("(b) selection-free step length")

    # (c) seasonal direction: preferred heading arrows + persistence
    a = fig.add_subplot(gs[0, 2])
    m = seas.iloc[::14]
    strength = m["head_strength"].values
    ang = np.radians(m["head_dir_deg"].values)
    sc = 30 / max(strength.max(), 1e-9)
    a.quiver(m["doy"], np.zeros(len(m)), strength * np.sin(ang) * sc,
             strength * np.cos(ang) * sc, angles="xy", scale_units="xy", scale=1,
             color=C["issf_time_angle"], width=0.006)
    a.set_xlim(-10, 380); a.set_ylim(-35, 35); a.set_yticks([])
    a.set_xticks(month_ticks); a.set_xticklabels(month_labs)
    a.text(0.02, 0.97, "arrow: preferred compass heading (up = north)\nlength: strength "
           f"(max {strength.max():.2f})", transform=a.transAxes, va="top", fontsize=7)
    a.set_title("(c) preferred travel direction")

    # (d) seasonal turning-angle persistence and mean turn
    a = fig.add_subplot(gs[1, 0])
    a.plot(doy, seas["turn_kappa"], color=C["issf_time_angle"], lw=2)
    a.set_xticks(month_ticks); a.set_xticklabels(month_labs)
    a.set_ylabel("turning-angle concentration κ")
    a.set_title("(d) directional persistence")

    # (e) forecast improvement over kernel
    a = fig.add_subplot(gs[1, 1])
    cols = ["energy_2d_m", "crps_step_m", "es_direction_rad"]
    lab = ["endpoint\n(2-D)", "step\nlength", "direction"]
    models = ["issf_int", "issf_linear_time", "issf_time_angle"]
    sub = impr[impr.split == "test_temporal"].set_index("model")
    ind = impr[impr.split == "test_individual"].set_index("model")
    w = 0.26
    for j, mname in enumerate(models):
        x = np.arange(3) + (j - 1) * w
        a.bar(x, sub.loc[mname, cols].values.astype(float), width=w - 0.03,
              color=C[mname], label=NICE[mname])
        a.scatter(x, ind.loc[mname, cols].values.astype(float), marker="D", s=40,
                  color="white", edgecolor="#191919", lw=1.2, zorder=3,
                  label="held-out individuals" if j == 0 else None)
    a.axhline(0, color="#9c9c9c", lw=1)
    a.set_xticks(range(3)); a.set_xticklabels(lab)
    a.set_ylim(0, 2.0)
    a.set_ylabel("% better than movement kernel")
    a.set_title("(e) one-day forecast skill")
    a.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2,
             title="bars: next year (test_temporal)", title_fontsize=7)

    # (f) example heading forecast
    a = fig.add_subplot(gs[1, 2], projection="polar")
    a.set_theta_zero_location("N"); a.set_theta_direction(-1)
    s = "test_temporal"
    d = data[s]
    Pk, Pa = probs_all[(s, "kernel")], probs_all[(s, "issf_time_angle")]
    gain = (Pa / Pk).max(1)
    i = int(np.argsort(gain)[int(0.95 * len(gain))])
    bins = np.linspace(-np.pi, np.pi, 25)
    hh = d["heading"][i, :-1].numpy()
    for P, mname in [(Pk, "kernel"), (Pa, "issf_time_angle")]:
        hist, _ = np.histogram(hh, bins=bins, weights=P[i])
        a.step(np.r_[bins[:-1], bins[0] + 2 * np.pi], np.r_[hist, hist[0]], where="post",
               color=C[mname], lw=2, label=NICE[mname])
    obs = d["heading"][i, -1].item()
    a.plot([obs, obs], [0, a.get_ylim()[1]], color=C["observed"], lw=2, label="observed heading")
    date = pd.to_datetime(int(d["timestamp_ns"][i])).strftime("%d %b %Y")
    a.set_title(f"(f) heading forecast, {date}", pad=20)
    a.set_yticklabels([])
    a.legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.95, 1.1))

    fig.tight_layout()
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    fig.savefig(FIG, dpi=150)


if __name__ == "__main__":
    main()
