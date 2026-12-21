#!/usr/bin/env python3
"""Drift diffusion model fitting and predictive checks for transitive inference.

Associated article: Segreti et al., Scientific Reports (2026).
https://doi.org/10.1038/s41598-026-84867-4

Only the four models reported in Figure 5 are implemented.
"""

import os
import argparse
from datetime import datetime
import json
import platform
from importlib.metadata import version
import traceback
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from joblib import Parallel, delayed
from scipy.stats import gaussian_kde

from pyddm import Model, Sample, Fittable, LossRobustLikelihood
from pyddm.functions import get_model_loss
from pyddm.models import Drift, Bound, NoiseConstant
from pyddm.models.overlay import OverlayNonDecision, Overlay, OverlayChain
from pyddm.solution import Solution
from pyddm.models.ic import ICPointSourceCenter

# -----------------------------------------------------------------
# CONSTANTS
# -----------------------------------------------------------------
N_JOBS = 10
N_SIM  = 5000
DT_SIM = 0.01
T_MAX  = 2.5


# -----------------------------------------------------------------
# DISPLAY NAMES
# -----------------------------------------------------------------
MODEL_DISPLAY_NAMES = {
    'Linear Drift & constant boundary': 'Drift only',
    'Collapsing':                       'Drift + Collapsing',
    'Null':                             'Null',
    'CollapsingGuess':                  'Drift + Collapsing + Fast guesses',
}

def _display(mname):
    return MODEL_DISPLAY_NAMES.get(mname, mname)

# -----------------------------------------------------------------
# MODEL COLORS
# -----------------------------------------------------------------
MODEL_COLORS = {
    'Linear Drift & constant boundary': '#4E79A7',
    'Collapsing':                       '#F28E2B',
    'Null':                             '#59A14F',
    'CollapsingGuess':                  '#9C755F',
}

# -----------------------------------------------------------------
# Helper: tight y-limits with padding
# -----------------------------------------------------------------
def _tight_ylim_padded(values, rel_pad=0.08, lo_clip=None, hi_clip=None):
    flat = []
    for v in values:
        if isinstance(v, tuple):
            m, s = np.asarray(v[0]), np.asarray(v[1])
            flat.extend((m - s)[~np.isnan(m - s)].tolist())
            flat.extend((m + s)[~np.isnan(m + s)].tolist())
        else:
            arr = np.asarray(v)
            flat.extend(arr[~np.isnan(arr)].tolist())
    if not flat:
        ymin, ymax = (0, 100) if lo_clip == 0 else (0, 1)
    else:
        ymin, ymax = min(flat), max(flat)
    span = ymax - ymin if ymax != ymin else 1.0
    ymin -= span * rel_pad
    ymax += span * rel_pad
    if lo_clip is not None:
        ymin = max(lo_clip, ymin)
    if hi_clip is not None:
        ymax = min(hi_clip, ymax)
    return ymin, ymax


def _add_n_annotation(ax, n):
    ax.text(0.97, 0.97, f'$N$ = {n}',
            transform=ax.transAxes, ha='right', va='top',
            fontsize=8, color='#333333', style='italic',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                      edgecolor='#CCCCCC', linewidth=0.6, alpha=0.85))


def _style_ax(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel, fontsize=9, labelpad=4)
    ax.set_ylabel(ylabel, fontsize=9, labelpad=4)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(0.7)
    ax.spines['bottom'].set_linewidth(0.7)
    ax.tick_params(axis='both', which='major', labelsize=8,
                   length=3.5, width=0.7, direction='out')
    ax.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#DDDDDD', zorder=0)
    ax.set_axisbelow(True)

# -----------------------------------------------------------------
# CAF
# -----------------------------------------------------------------
def _compute_caf(rts, responses, n_bins=6):
    rts       = np.asarray(rts, dtype=float)
    responses = np.asarray(responses, dtype=float)
    valid     = ~np.isnan(rts) & ~np.isnan(responses)
    rts, responses = rts[valid], responses[valid]
    if len(rts) < n_bins * 2:
        return None, None
    q  = np.percentile(rts, np.linspace(0, 100, n_bins + 1))
    cx, cy = [], []
    for i in range(n_bins):
        m = (rts >= q[i]) & (rts <= q[i + 1])
        if m.sum() > 0:
            cx.append(np.median(rts[m]))
            cy.append(np.mean(responses[m]))
    return np.array(cx), np.array(cy)

# -----------------------------------------------------------------
# Accuracy and RT per symbolic distance
# -----------------------------------------------------------------
def _compute_acc_per_sd(df_subj, sim_per_model):
    sds = list(range(1, 6))
    acc_obs, acc_obs_sem = [], []
    for sd in sds:
        trials = df_subj[df_subj['symbolic_distance'] == sd]['correct']
        if len(trials) > 0:
            acc_obs.append(trials.mean() * 100)
            acc_obs_sem.append(trials.sem() * 100)
        else:
            acc_obs.append(np.nan)
            acc_obs_sem.append(np.nan)
    acc_sim = {}
    for mname, sd_dict in sim_per_model.items():
        vals = []
        for sd in sds:
            rc  = sd_dict[sd]['correct']
            re  = sd_dict[sd]['error']
            tot = len(rc) + len(re)
            vals.append(len(rc) / tot * 100 if tot > 0 else np.nan)
        acc_sim[mname] = np.array(vals)
    return np.array(acc_obs), np.array(acc_obs_sem), acc_sim


def _compute_rt_per_sd(df_subj, sim_per_model):
    sds = list(range(1, 6))
    rt_obs, rt_obs_sem = [], []
    for sd in sds:
        trials = df_subj[df_subj['symbolic_distance'] == sd]['rt'].dropna()
        if len(trials) > 1:
            rt_obs.append(trials.mean())
            rt_obs_sem.append(trials.sem())
        elif len(trials) == 1:
            rt_obs.append(trials.mean())
            rt_obs_sem.append(np.nan)
        else:
            rt_obs.append(np.nan)
            rt_obs_sem.append(np.nan)
    rt_sim = {}
    for mname, sd_dict in sim_per_model.items():
        vals = []
        for sd in sds:
            all_rt = np.concatenate([sd_dict[sd]['correct'], sd_dict[sd]['error']])
            vals.append(all_rt.mean() if len(all_rt) > 0 else np.nan)
        rt_sim[mname] = np.array(vals)
    return np.array(rt_obs), np.array(rt_obs_sem), rt_sim


# ================================================================
# DDM COMPONENTS
# ================================================================

class DriftLinearSD(Drift):
    """Linear drift: drift = intercept + slope * symbolic_distance."""
    name = 'DriftLinearSD'
    required_parameters = ['intercept', 'slope']
    required_conditions = ['symbolic_distance']

    def get_drift(self, t, x, conditions, **kwargs):
        return self.intercept + self.slope * conditions['symbolic_distance']


class DriftConstant(Drift):
    """Constant drift (Null model — no SD effect)."""
    name = 'DriftConstant'
    required_parameters = ['drift_val']

    def get_drift(self, t, x, conditions, **kwargs):
        return self.drift_val


class BoundConstant(Bound):
    """Fixed symmetric boundary ±B."""
    name = 'BoundConstant'
    required_parameters = ['B']

    def get_bound(self, t, conditions, **kwargs):
        return self.B


class BoundCollapsing(Bound):
    """Exponentially collapsing boundary: B(t) = B0 * exp(-t / tau)."""
    name = 'BoundCollapsing'
    required_parameters = ['B0', 'tau']

    def get_bound(self, t, conditions, **kwargs):
        return self.B0 * np.exp(-t / self.tau)


class OverlayFastGuess(Overlay):
    """
    Fast-guess mixture (Ollman, 1966; Ratcliff & Kang, 2021).

    On a proportion `pguess` of trials the child does not accumulate evidence
    but responds at chance (50% correct / 50% error) with a fast RT drawn from
    a Gaussian with mean `mu_guess` and SD `sd_guess` (seconds, total RT).
    On the remaining trials the normal diffusion process applies:

        p(choice, t) = (1 - pguess) * p_DDM(choice, t) + pguess * 0.5 * g(t)

    Must be applied AFTER the non-decision time (see OverlayChain below),
    because the guess RT distribution is expressed on the observed-RT scale.
    """
    name = 'OverlayFastGuess'
    required_parameters = ['pguess', 'mu_guess', 'sd_guess']

    def apply(self, solution):
        m     = solution.model
        t     = m.t_domain()
        p     = float(self.pguess)
        g     = np.exp(-0.5 * ((t - float(self.mu_guess)) / float(self.sd_guess)) ** 2)
        g_sum = g.sum()
        g     = g / g_sum if g_sum > 0 else np.zeros_like(t)   # mass per time bin
        upper = solution.choice_upper * (1 - p) + 0.5 * p * g
        lower = solution.choice_lower * (1 - p) + 0.5 * p * g
        undec = None if solution.undec is None else solution.undec * (1 - p)
        return Solution(upper, lower, m, solution.conditions, undec,
                        solution.evolution)


# ================================================================
# MODEL FACTORIES
# ================================================================

def _base_kwargs():
    return dict(IC=ICPointSourceCenter(), dt=0.01, dx=0.01, T_dur=T_MAX)


def m_const():
    """Drift only: linear drift + constant boundary."""
    return Model(
        DriftLinearSD(intercept=Fittable(-10, 10), slope=Fittable(-5, 5)),
        noise=NoiseConstant(noise=1),
        bound=BoundConstant(B=Fittable(0.3, 5)),
        overlay=OverlayNonDecision(nondectime=Fittable(0, 0.7)),
        **_base_kwargs())


def m_collapsing():
    """Drift + Collapsing: linear drift + exponentially collapsing boundary."""
    return Model(
        DriftLinearSD(intercept=Fittable(-10, 10), slope=Fittable(-5, 5)),
        noise=NoiseConstant(noise=1),
        bound=BoundCollapsing(B0=Fittable(0.3, 5), tau=Fittable(0.01, 10)),
        overlay=OverlayNonDecision(nondectime=Fittable(0, 0.7)),
        **_base_kwargs())


def create_model_null():
    """Null: constant drift (no SD effect) + constant boundary."""
    return Model(
        drift=DriftConstant(drift_val=Fittable(0, 10)),
        noise=NoiseConstant(noise=1),
        bound=BoundConstant(B=Fittable(0.3, 5)),
        overlay=OverlayNonDecision(nondectime=Fittable(0, 0.7)),
        IC=ICPointSourceCenter(), dx=0.01, dt=0.01, T_dur=T_MAX)


def m_collapsing_guess(mu_lo=0.0, mu_hi=T_MAX, sd_hi=1.0):
    """
    Drift + Collapsing + Fast guesses (children FE only).
    Collapsing boundary accounts for slow errors; a fast-guess mixture
    (responses at chance with short RTs) accounts for fast errors.
    8 free parameters: intercept, slope, B0, tau, ndt, pguess, mu_guess, sd_guess.
    Mean starting point at the centre, no starting-point variability.

    Guess-time bounds (logic of Ratcliff & Kang, 2021: fast guesses occupy
    the part of the RT distribution where accuracy is at chance, which our
    CAF criterion defines as the two fastest of 10 bins):
        mu_guess in [min RT, 20th percentile of the subject's RTs]
        sd_guess in [0.01, max((20th percentile - min RT) / 2, 0.02)]
    A minimum 0.02 s width is imposed on the mean-guess bounds.
    These per-subject bounds are passed by fit_all_models_parallel.
    The wide defaults are used only to rebuild already-fitted models
    (set_model_parameters) for simulations and figures.
    """
    return Model(
        drift=DriftLinearSD(intercept=Fittable(-10, 10), slope=Fittable(-5, 5)),
        noise=NoiseConstant(noise=1),
        bound=BoundCollapsing(B0=Fittable(0.3, 5), tau=Fittable(0.01, 10)),
        overlay=OverlayChain(overlays=[
            OverlayNonDecision(nondectime=Fittable(0, 0.7)),
            OverlayFastGuess(pguess=Fittable(0.0, 0.3),
                             mu_guess=Fittable(mu_lo, mu_hi),
                             sd_guess=Fittable(0.01, sd_hi)),
        ]),
        **_base_kwargs())


# Fraction of the RT distribution that defines "fast" (2 of 10 CAF bins)
GUESS_RT_PERCENTILE = 20


def _guess_bounds(rts):
    """Per-subject bounds for the guess-time distribution (seconds)."""
    rts = np.asarray(rts, dtype=float)
    rts = rts[np.isfinite(rts)]
    lo  = float(np.min(rts))
    hi  = float(np.percentile(rts, GUESS_RT_PERCENTILE))
    if hi - lo < 0.02:                 # safety: Fittable needs lo < hi
        hi = lo + 0.02
    sd_hi = max((hi - lo) / 2.0, 0.02)
    return lo, hi, sd_hi


BASE_MODEL_FACTORIES = {
    'Linear Drift & constant boundary': m_const,
    'Collapsing':                       m_collapsing,
    'Null':                             create_model_null,
}

# Extended factories (children only)
# Fast-error children: the three base models and the fast-guess extension.
CHILDREN_FE_MODEL_FACTORIES = {
    **BASE_MODEL_FACTORIES,
    'CollapsingGuess': m_collapsing_guess,
}
plt.rcParams.update({'svg.fonttype': 'none'})


# GROUP CONFIGURATIONS
# ================================================================

# Legacy spreadsheet headers are supported for compatibility. RT is in seconds
# in the human files and milliseconds in the original monkey files.
HUMAN_COLUMNS = {
    'symbolicdistance': 'symbolic_distance',
    'symbolic distance': 'symbolic_distance',
    'distance': 'symbolic_distance',
    'reactiontime': 'rt',
    'reaction time': 'rt',
    'reaction time (ms)': 'rt',  # legacy human files already use seconds
    'reaction rt definito (ms)': 'rt',
    'reaction rt latency (ms)': 'latency',
    'latency': 'latency',
    'response': 'correct',
    'correct': 'correct',
}
MONKEY_COLUMNS = {
    'reaction rt definito (ms)': 'rt',
    'distanza simbolica': 'symbolic_distance',
    'corretto': 'correct',
}


# ================================================================
# DATA LOADING
# ================================================================

def load_data(base_folder: str, condition: str, col_map: dict,
              rt_scale=None) -> pd.DataFrame:
    dfs = []
    for file in sorted(Path(base_folder).glob('*.xls*')):
        df = pd.read_excel(file)
        df = df.replace(r"^\s*$", np.nan, regex=True)
        df.columns = df.columns.str.strip().str.lower()
        df = df.rename(columns=col_map)
        if 'rt' not in df.columns:
            for alt in ('rt_def', 'latency'):
                if alt in df.columns:
                    df['rt'] = df[alt]
                    break
        if 'rt' not in df.columns or 'symbolic_distance' not in df.columns:
            raise ValueError(f"{file.name}: missing RT or symbolic distance column")
        df['rt'] = pd.to_numeric(df['rt'], errors='coerce')
        if rt_scale is not None:
            df['rt'] = df['rt'] / rt_scale
        for col in ('rt_def', 'latency'):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=['symbolic_distance', 'rt'])
        sd = pd.to_numeric(df['symbolic_distance'], errors='coerce')
        if not sd.isin(range(1, 6)).all():
            raise ValueError(f"{file.name}: symbolic distance must be an integer from 1 to 5")
        df['symbolic_distance'] = sd.astype(int)
        if 'correct' not in df.columns:
            raise ValueError(f"{file.name}: missing correctness column")
        correct = pd.to_numeric(df['correct'], errors='coerce')
        if not correct.isin([0, 1]).all():
            raise ValueError(f"{file.name}: correctness must be 0 (error) or 1 (correct)")
        df['correct'] = correct.astype(int)
        df['subject']  = file.stem
        df['condition'] = condition
        dfs.append(df)
    if not dfs:
        raise ValueError(f'No Excel files found in {base_folder}')
    full_df = pd.concat(dfs, ignore_index=True)

    # IQR filter per subject (same rule as before; written with transform so it
    # works with pandas 3, where groupby().apply() drops the 'subject' column)
    g_rt = full_df.groupby('subject')['rt']
    q1   = g_rt.transform(lambda s: s.quantile(0.25))
    q3   = g_rt.transform(lambda s: s.quantile(0.75))
    iqr  = q3 - q1
    keep = (full_df['rt'] >= q1 - 1.5 * iqr) & (full_df['rt'] <= q3 + 1.5 * iqr)
    filtered = full_df[keep].reset_index(drop=True)
    lost = set(full_df['subject']) - set(filtered['subject'])
    if lost:
        raise ValueError(f"No valid trials retained for: {sorted(lost)}")
    return filtered


def load_no_delay_data(base_folder: str, monkey_name: str,
                       col_map: dict, rt_scale: float = 1000) -> pd.DataFrame:
    base = Path(base_folder)
    if not base.exists():
        raise ValueError(f"Folder not found: {base_folder}")
    dfs = []
    for cond_dir in sorted(base.iterdir()):
        if not cond_dir.is_dir():
            continue
        condition = cond_dir.name
        files = sorted(cond_dir.glob('*.xls*'))
        if not files:
            print(f"  ⚠ No files in {monkey_name}/{condition}")
            continue
        print(f"\n  {monkey_name} | condition: {condition}  ({len(files)} files)")
        for file in files:
            try:
                df = pd.read_excel(file)
            except Exception as e:
                raise ValueError(f"Cannot read {file.name}: {e}") from e
            df = df.replace(r"^\s*$", np.nan, regex=True)
            df.columns = df.columns.str.strip().str.lower()
            df = df.rename(columns=col_map)
            if 'rt' not in df.columns:
                raise ValueError(f"{file.name}: missing RT column")
            if 'symbolic_distance' not in df.columns:
                raise ValueError(f"{file.name}: missing symbolic distance column")
            df['rt'] = pd.to_numeric(df['rt'], errors='coerce') / rt_scale
            df = df.dropna(subset=['symbolic_distance', 'rt'])
            if df.empty:
                continue
            sd = pd.to_numeric(df['symbolic_distance'], errors='coerce')
            if sd.min() == 0:
                sd = sd + 1
                print("    Symbolic distance remapped: 0-4 to 1-5")
            if not sd.isin(range(1, 6)).all():
                raise ValueError(f"{file.name}: symbolic distance must be 1-5 after remapping")
            df['symbolic_distance'] = sd.astype(int)
            if 'correct' not in df.columns:
                raise ValueError(f"{file.name}: missing correctness column")
            correct = pd.to_numeric(df['correct'], errors='coerce')
            if not correct.isin([0, 1]).all():
                raise ValueError(f"{file.name}: correctness must be 0 (error) or 1 (correct)")
            df['correct'] = correct.astype(int)
            session_label    = f"{monkey_name}_{condition}_{file.stem}"
            df['subject']   = session_label
            df['monkey']     = monkey_name
            df['condition']  = condition
            df['session_id'] = file.stem
            q1, q3 = df['rt'].quantile([0.25, 0.75])
            iqr    = q3 - q1
            df     = df[(df['rt'] >= q1 - 1.5 * iqr) &
                        (df['rt'] <= q3 + 1.5 * iqr)]
            if len(df) < 10:
                raise ValueError(f"{session_label}: fewer than 10 trials after IQR filtering")
            first4 = df['rt'].dropna().head(4).round(4).tolist()
            print(f"    ✓ {session_label}: {len(df)} trials  |  first 4 RT (s): {first4}")
            dfs.append(df)
    if not dfs:
        raise ValueError(f'No valid data found in {base_folder}')
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"\n  {monkey_name}: {len(full_df)} total trials, "
          f"{full_df['subject'].nunique()} sessions\n")
    return full_df


# ================================================================
# FITTING
# ================================================================

def fit_one(subject, cond, samp, mname, factory):
    """Fit a single model for one subject/condition pair."""
    try:
        mdl  = factory()
        mdl.fit(samp, lossfunction=LossRobustLikelihood, verbose=False)

        vals = mdl.get_model_parameters()
        names = list(mdl.get_model_parameter_names())
        logL  = -get_model_loss(mdl, samp, LossRobustLikelihood)
        aic   = 2 * len(vals) - 2 * logL
        print(f"  [{mname}] {subject}|{cond}: AIC={aic:.1f}")
        return {'subject': subject, 'condition': cond, 'model': mname,
                'aic': aic, 'param_list': vals, 'param_names': names}
    except Exception as exc:
        print('[ERROR]', subject, cond, mname, '→', exc)
        traceback.print_exc()
        return None


def fit_all_models_parallel(df: pd.DataFrame, model_factories: dict) -> pd.DataFrame:
    """Fit all models for every subject/condition in parallel."""
    tasks = []
    for (subject, cond), grp in df.groupby(['subject', 'condition']):
        if len(grp) < 10:
            raise ValueError(f"{subject}|{cond}: fewer than 10 trials after filtering")
        if not np.isfinite(grp['rt']).all() or (grp['rt'] <= 0).any():
            raise ValueError(f"{subject}|{cond}: RT must be positive and finite")
        if grp['rt'].max() > T_MAX:
            raise ValueError(f"{subject}|{cond}: RT exceeds the {T_MAX:g} s model duration. Check RT units or input data.")
        samp = Sample.from_pandas_dataframe(grp[['rt', 'correct', 'symbolic_distance']], 'rt', 'correct')
        for mname, factory in model_factories.items():
            if mname == 'CollapsingGuess':
                # per-subject guess-time bounds (see m_collapsing_guess)
                lo, hi, sd_hi = _guess_bounds(grp['rt'].values)
                print(f"  [CollapsingGuess] {subject}: mu_guess in "
                      f"[{lo:.3f}, {hi:.3f}] s, sd_guess in [0.010, {sd_hi:.3f}] s")
                factory = partial(m_collapsing_guess,
                                  mu_lo=lo, mu_hi=hi, sd_hi=sd_hi)
            tasks.append((subject, cond, samp, mname, factory))
    results = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(fit_one)(*t) for t in tasks)
    if not results or any(r is None or not np.isfinite(r['aic']) for r in results):
        raise RuntimeError("One or more model fits failed; see the messages above.")
    return pd.DataFrame(results)


# ================================================================
# SIMULATION
# ================================================================

def _simulate_model(mdl, sd, n=N_SIM, dt=DT_SIM, t_max=T_MAX):
    """
    Simulate N_SIM trials for a fitted model at a given symbolic distance.
    Uses pyddm's built-in solver; falls back to manual MC if needed.
    """
    conditions = {'symbolic_distance': int(sd)}
    try:
        sol    = mdl.solve(conditions=conditions)
        t      = sol.model.t_domain()
        dt_    = float(sol.model.dt)
        upper  = np.nan_to_num(np.array(sol.choice_upper, dtype=float),
                               nan=0., posinf=0., neginf=0.)
        lower  = np.nan_to_num(np.array(sol.choice_lower, dtype=float),
                               nan=0., posinf=0., neginf=0.)
        upper  = np.maximum(upper, 0.)
        lower  = np.maximum(lower, 0.)
        total  = float((upper + lower).sum()) * dt_
        if not np.isfinite(total) or total <= 1e-12:
            raise ValueError("Invalid distribution")
        upper /= total; lower /= total
        pu = upper * dt_; pl = lower * dt_
        su = float(np.clip(pu.sum(), 0., 1.))
        sl = float(np.clip(pl.sum(), 0., 1. - su))
        n_u = np.random.binomial(n, su)
        p_lc = 0. if (1. - su) <= 1e-12 else np.clip(sl / (1. - su), 0., 1.)
        n_l  = np.random.binomial(n - n_u, p_lc)
        rc = (t[np.random.choice(len(t), size=n_u, p=pu / su)]
              if n_u > 0 and su > 1e-10 else np.array([]))
        re = (t[np.random.choice(len(t), size=n_l, p=pl / sl)]
              if n_l > 0 and sl > 1e-10 else np.array([]))
        return rc, re
    except Exception as e:
        print(f"      ⚠ sim failed (sd={sd}): {e} — falling back to MC")
        return _simulate_model_mc(mdl, sd, n, dt, t_max)


def _simulate_model_mc(mdl, sd, n=N_SIM, dt=DT_SIM, t_max=T_MAX):
    """Manual Euler-Maruyama Monte-Carlo fallback."""
    conditions = {'symbolic_distance': int(sd)}
    drift_dep  = mdl.get_dependence('drift')
    noise_dep  = mdl.get_dependence('noise')
    bound_dep  = mdl.get_dependence('bound')
    overlay    = mdl.get_dependence('overlay')
    sqrt_dt    = np.sqrt(dt)
    t_grid     = np.arange(0, t_max, dt)
    rts_c, rts_e = [], []
    sub_overlays = getattr(overlay, 'overlays', [overlay])
    ndt   = next((float(o.nondectime) for o in sub_overlays
                  if hasattr(o, 'nondectime')), 0.0)
    guess = next((o for o in sub_overlays if isinstance(o, OverlayFastGuess)), None)

    for i in range(n):
        # Fast-guess trial: chance response with fast RT
        if guess is not None and np.random.rand() < float(guess.pguess):
            rt_g = max(np.random.normal(float(guess.mu_guess),
                                        float(guess.sd_guess)), 0.0)
            (rts_c if np.random.rand() < 0.5 else rts_e).append(rt_g)
            continue
        x = 0.0
        for t in t_grid:
            d = drift_dep.get_drift(t=t, x=x, conditions=conditions)
            s = noise_dep.get_noise(t=t, x=x, conditions=conditions)
            b = bound_dep.get_bound(t=t, conditions=conditions)
            x += d * dt + s * sqrt_dt * np.random.randn()
            if x >= b:
                rts_c.append(t + ndt); break
            elif x <= -b:
                rts_e.append(t + ndt); break
    return np.array(rts_c), np.array(rts_e)


# ================================================================
# SINGLE-SUBJECT FIGURE
# ================================================================

def plot_subject_multimodel(label, df_subj, sim_per_model,
                             aic_map, best_model, out_dir):
    """
    Plot RT distributions, accuracy per SD, mean RT per SD, and CAF
    for a single subject/session, overlaying all fitted models.

    """
    plt.rcParams.update({
        'svg.fonttype':     'none',
        'font.family':      'sans-serif',
        'font.size':        9,
        'axes.linewidth':   0.7,
        'figure.facecolor': 'white',
        'axes.facecolor':   'white',
    })


    all_rts = df_subj['rt'].dropna().values
    x_max   = min(np.percentile(all_rts, 99) * 1.3, 3.0) if len(all_rts) > 0 else 3.0
    xs_grid = np.linspace(0, x_max, 500)

    n_correct = int((df_subj['correct'] == 1).sum())
    n_error   = int((df_subj['correct'] == 0).sum())
    n_total   = len(df_subj)

    fig_ttl = f"{label}  |  Best model: {_display(best_model)}"

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(fig_ttl, fontsize=12, fontweight='bold', y=0.985, color='#111111')

    gs1 = gridspec.GridSpec(1, 2, figure=fig, top=0.93, bottom=0.55,
                            hspace=0.05, wspace=0.30)
    gs2 = gridspec.GridSpec(1, 3, figure=fig, top=0.47, bottom=0.09,
                            hspace=0.05, wspace=0.36)

    ax_corr = fig.add_subplot(gs1[0, 0])
    ax_err  = fig.add_subplot(gs1[0, 1])
    ax_acc  = fig.add_subplot(gs2[0, 0])
    ax_rt   = fig.add_subplot(gs2[0, 1])
    ax_caf  = fig.add_subplot(gs2[0, 2])

    def _rt_panel(ax, correct_val, sim_key, title, n_ann):
        obs   = df_subj[df_subj['correct'] == correct_val]['rt'].dropna().values
        n_obs = len(obs)
        if n_obs > 3:
            obs_c = obs[obs < x_max]
            if len(obs_c) > 3:
                try:
                    k = gaussian_kde(obs_c, bw_method=0.12)
                    ax.fill_between(xs_grid, k(xs_grid), alpha=0.22,
                                    color='#999999', zorder=2)
                    ax.plot(xs_grid, k(xs_grid), color='#333333', lw=1.6, zorder=3)
                except Exception:
                    pass
        else:
            ax.text(0.5, 0.5, f'N={n_obs} (insufficient)',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=9, color='#CC0000')

        for mname, sd_dict in sim_per_model.items():
            sim_all = np.concatenate([sd_dict[sd][sim_key] for sd in range(1, 6)])
            if len(sim_all) > 10:
                sim_c = sim_all[sim_all < x_max]
                if len(sim_c) > 5:
                    try:
                        k   = gaussian_kde(sim_c, bw_method=0.12)
                        col = MODEL_COLORS.get(mname, '#555555')
                        lw  = 2.4 if mname == best_model else 1.5
                        ls  = '-'  if mname == best_model else '--'
                        ax.plot(xs_grid, k(xs_grid), color=col, lw=lw,
                                linestyle=ls, alpha=0.92, zorder=4)
                    except Exception:
                        pass

        _style_ax(ax, 'RT (s)', 'Density', title)
        ax.set_xlim(0, x_max)
        ax.yaxis.grid(False)
        _add_n_annotation(ax, n_ann)

    _rt_panel(ax_corr, correct_val=1, sim_key='correct',
              title='RT Distribution — Correct Responses (all SD)', n_ann=n_correct)
    _rt_panel(ax_err,  correct_val=0, sim_key='error',
              title='RT Distribution — Error Responses (all SD)',   n_ann=n_error)

    # Legend
    leg_handles = [mpatches.Patch(facecolor='#BBBBBB', alpha=0.55,
                                   edgecolor='none', linewidth=0)]
    leg_labels  = ['Observed']
    for mname in sim_per_model:
        col   = MODEL_COLORS.get(mname, '#555555')
        lw    = 2.4 if mname == best_model else 1.5
        ls    = '-'  if mname == best_model else '--'
        lbl   = f'{_display(mname)}   (AIC = {aic_map.get(mname, 0):.1f})'
        h = mlines.Line2D([], [], color=col, lw=lw, linestyle=ls,
                          solid_capstyle='round')
        leg_handles.append(h)
        leg_labels.append(lbl)
    leg = ax_corr.legend(leg_handles, leg_labels, fontsize=8.2, frameon=False,
                          loc='upper right', handlelength=1.8, handleheight=1.1,
                          handletextpad=0.55, borderpad=0.0, labelspacing=0.55)
    for text in leg.get_texts():
        text.set_color('#222222')

    # Accuracy per SD
    sds = np.arange(1, 6)
    acc_obs, acc_obs_sem, acc_sim = _compute_acc_per_sd(df_subj, sim_per_model)
    ylim_vals = [(acc_obs, acc_obs_sem)]
    ax_acc.errorbar(sds, acc_obs, yerr=acc_obs_sem,
                    fmt='o-', color='#111111', lw=2.0, ms=7,
                    capsize=3.5, capthick=1.2, elinewidth=1.2,
                    zorder=5, clip_on=False, solid_capstyle='round')
    for mname, vals in acc_sim.items():
        col = MODEL_COLORS.get(mname, '#555555')
        lw  = 2.0 if mname == best_model else 1.4
        ls  = '-'  if mname == best_model else '--'
        ax_acc.plot(sds, vals, marker='s', linestyle=ls, color=col,
                    lw=lw, ms=5.5, alpha=0.9, zorder=4, clip_on=False)
        ylim_vals.extend(vals[~np.isnan(vals)].tolist())
    ymin_a, ymax_a = _tight_ylim_padded(ylim_vals, rel_pad=0.10, lo_clip=0)
    ax_acc.set_ylim(ymin_a, ymax_a)
    ax_acc.set_xticks(sds)
    _style_ax(ax_acc, 'Symbolic Distance', 'Accuracy (%)', 'Accuracy per SD')
    _add_n_annotation(ax_acc, n_total)

    # Mean RT per SD
    rt_obs, rt_obs_sem, rt_sim = _compute_rt_per_sd(df_subj, sim_per_model)
    ylim_rt = [(rt_obs, rt_obs_sem)]
    ax_rt.errorbar(sds, rt_obs, yerr=rt_obs_sem,
                   fmt='o-', color='#111111', lw=2.0, ms=7,
                   capsize=3.5, capthick=1.2, elinewidth=1.2,
                   zorder=5, clip_on=False, solid_capstyle='round')
    for mname, vals in rt_sim.items():
        col = MODEL_COLORS.get(mname, '#555555')
        lw  = 2.0 if mname == best_model else 1.4
        ls  = '-'  if mname == best_model else '--'
        ax_rt.plot(sds, vals, marker='s', linestyle=ls, color=col,
                   lw=lw, ms=5.5, alpha=0.9, zorder=4, clip_on=False)
        ylim_rt.extend(vals[~np.isnan(vals)].tolist())
    ymin_r, ymax_r = _tight_ylim_padded(ylim_rt, rel_pad=0.12, lo_clip=0)
    ax_rt.set_ylim(ymin_r, ymax_r)
    ax_rt.set_xticks(sds)
    _style_ax(ax_rt, 'Symbolic Distance', 'Mean RT (s)', 'Mean RT per SD')
    _add_n_annotation(ax_rt, n_total)

    # CAF
    caf_y_vals = []
    cx, cy = _compute_caf(df_subj['rt'].values, df_subj['correct'].values)
    if cx is not None:
        ax_caf.plot(cx, cy * 100, 'o-', color='#111111', lw=2.0, ms=7,
                    zorder=5, clip_on=False, solid_capstyle='round')
        caf_y_vals.extend((cy * 100).tolist())
    for mname, sd_dict in sim_per_model.items():
        all_rt2, all_ac = [], []
        for sd in range(1, 6):
            all_rt2.extend(sd_dict[sd]['correct'].tolist() + sd_dict[sd]['error'].tolist())
            all_ac.extend([1] * len(sd_dict[sd]['correct']) + [0] * len(sd_dict[sd]['error']))
        sx, sy = _compute_caf(np.array(all_rt2), np.array(all_ac))
        if sx is not None:
            col = MODEL_COLORS.get(mname, '#555555')
            lw  = 2.0 if mname == best_model else 1.4
            ls  = '-'  if mname == best_model else '--'
            ax_caf.plot(sx, sy * 100, marker='s', linestyle=ls, color=col,
                        lw=lw, ms=5.5, alpha=0.9, zorder=4, clip_on=False)
            caf_y_vals.extend((sy * 100).tolist())
    ymin_c, ymax_c = _tight_ylim_padded(caf_y_vals, rel_pad=0.10, lo_clip=0)
    ax_caf.set_ylim(ymin_c, ymax_c)
    ax_caf.axhline(50, color='#CCCCCC', lw=0.9, ls=':', zorder=1)
    _style_ax(ax_caf, 'RT (s)', 'Accuracy (%)', 'CAF (median)')
    _add_n_annotation(ax_caf, n_total)

    plt.tight_layout()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    safe = label.replace('/', '_').replace('\\', '_')
    fig.savefig(out_p / f"{safe}.png", dpi=150, bbox_inches='tight', facecolor='white')
    fig.savefig(out_p / f"{safe}.svg", format='svg', bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ figure saved: {safe}.png + .svg")


# ================================================================
# GROUP SUMMARY FIGURE
# ================================================================

def plot_group_summary(df_all, results, model_factories, out_dir,
                        fig_title="RT Distribution — Group Average",
                        fname="00_group_summary"):
    plt.rcParams.update({
        'svg.fonttype':     'none',
        'font.family':      'sans-serif',
        'font.size':        9,
        'axes.linewidth':   0.7,
        'figure.facecolor': 'white',
        'axes.facecolor':   'white',
    })
    print(f"\nGenerating group summary: {fig_title}")

    all_rts = df_all['rt'].dropna().values
    x_max   = min(np.percentile(all_rts, 99) * 1.3, 3.0) if len(all_rts) > 0 else 3.0
    xs_grid = np.linspace(0, x_max, 400)

    fig = plt.figure(figsize=(16, 9))
    fig.suptitle(fig_title, fontsize=13, fontweight='bold', y=0.98)

    gs1 = gridspec.GridSpec(1, 2, figure=fig, top=0.91, bottom=0.54, wspace=0.28)
    gs2 = gridspec.GridSpec(1, 3, figure=fig, top=0.46, bottom=0.09, wspace=0.35)

    ax_corr = fig.add_subplot(gs1[0, 0])
    ax_err  = fig.add_subplot(gs1[0, 1])
    ax_acc  = fig.add_subplot(gs2[0, 0])
    ax_rt   = fig.add_subplot(gs2[0, 1])
    ax_caf  = fig.add_subplot(gs2[0, 2])

    best_per_subj = results.loc[
        results.groupby(['subject', 'condition'])['aic'].idxmin()
    ].set_index('subject')['model'].to_dict()
    subjects  = results['subject'].unique()
    n_subj    = len(subjects)
    all_models = list(model_factories.keys())

    kde_corr_all = {m: [] for m in all_models}
    kde_err_all  = {m: [] for m in all_models}
    caf_obs_all  = []
    caf_sim_all  = {m: [] for m in all_models}
    acc_obs_all  = []
    acc_sim_all  = {m: [] for m in all_models}
    rt_obs_all   = []
    rt_sim_all   = {m: [] for m in all_models}

    for i, subject_id in enumerate(subjects):
        print(f"  [{i+1}/{n_subj}] {subject_id}")
        res_sub = results[results['subject'] == subject_id]
        df_sub  = df_all[df_all['subject'] == subject_id]

        cx, cy = _compute_caf(df_sub['rt'].values, df_sub['correct'].values)
        if cx is not None:
            caf_obs_all.append((cx, cy))

        acc_obs_all.append(np.array([
            df_sub[df_sub['symbolic_distance'] == sd]['correct'].mean() * 100
            if len(df_sub[df_sub['symbolic_distance'] == sd]) > 0 else np.nan
            for sd in range(1, 6)
        ]))
        rt_obs_all.append(np.array([
            df_sub[df_sub['symbolic_distance'] == sd]['rt'].dropna().mean()
            for sd in range(1, 6)
        ]))

        for mname, factory in model_factories.items():
            row_m = res_sub[res_sub['model'] == mname]
            if row_m.empty:
                continue
            mdl = factory()
            mdl.set_model_parameters(row_m.iloc[0]['param_list'])


            acc_by_sd, rt_by_sd = [], []
            all_rc, all_re = [], []
            all_rt_caf, all_ac_caf = [], []

            for sd in range(1, 6):
                rc, re = _simulate_model(mdl, sd)
                all_rc.extend(rc.tolist()); all_re.extend(re.tolist())
                tot = len(rc) + len(re)
                acc_by_sd.append(len(rc) / tot * 100 if tot > 0 else np.nan)
                pool = np.concatenate([rc, re])
                rt_by_sd.append(pool.mean() if len(pool) > 0 else np.nan)
                all_rt_caf.extend(rc.tolist() + re.tolist())
                all_ac_caf.extend([1] * len(rc) + [0] * len(re))

            for arr, store in [(np.array(all_rc), kde_corr_all),
                                (np.array(all_re), kde_err_all)]:
                a = arr[(arr > 0) & (arr < x_max)]
                if len(a) > 5:
                    try:
                        k = gaussian_kde(a, bw_method=0.12)
                        store[mname].append(k(xs_grid))
                    except Exception:
                        pass

            sx, sy = _compute_caf(np.array(all_rt_caf), np.array(all_ac_caf))
            if sx is not None:
                caf_sim_all[mname].append((sx, sy))
            acc_sim_all[mname].append(np.array(acc_by_sd))
            rt_sim_all[mname].append(np.array(rt_by_sd))


    def _mean_sem_curves(curves_list):
        if not curves_list:
            return None, None
        mat = np.vstack(curves_list)
        return mat.mean(axis=0), mat.std(axis=0) / np.sqrt(len(curves_list))

    def _interp_mean_sem(caf_list, rt_grid):
        interped = [np.interp(rt_grid, cx, cy, left=np.nan, right=np.nan)
                    for cx, cy in caf_list if len(cx) > 2]
        if not interped:
            return None, None, None
        mat = np.vstack(interped)
        m   = np.nanmean(mat, axis=0)
        sem = np.nanstd(mat, axis=0) / np.sqrt(
            np.maximum(np.sum(~np.isnan(mat), axis=0), 1))
        return rt_grid, m, sem

    def _n_best(mname):
        return sum(1 for s in subjects if best_per_subj.get(s) == mname)

    def _is_best_overall(mname):
        return _n_best(mname) == max(_n_best(m) for m in all_models)

    def _sd_mean_sem(data_list):
        mat = np.vstack(data_list)
        m   = np.nanmean(mat, axis=0)
        sem = np.nanstd(mat, axis=0) / np.sqrt(
            np.maximum(np.sum(~np.isnan(mat), axis=0), 1))
        return m, sem

    # RT density panels
    for ax, kde_all, correct_val, title in [
        (ax_corr, kde_corr_all, 1, 'RT Distribution — Correct responses (all SD)'),
        (ax_err,  kde_err_all,  0, 'RT Distribution — Error responses (all SD)'),
    ]:
        obs   = df_all[df_all['correct'] == correct_val]['rt'].dropna().values
        obs_c = obs[obs < x_max]
        if len(obs_c) > 5:
            try:
                k = gaussian_kde(obs_c, bw_method=0.12)
                ax.fill_between(xs_grid, k(xs_grid), alpha=0.25, color='#AAAAAA')
                ax.plot(xs_grid, k(xs_grid), color='#444444', lw=1.4)
            except Exception:
                pass
        for mname in all_models:
            m_curve, _ = _mean_sem_curves(kde_all[mname])
            if m_curve is None:
                continue
            col = MODEL_COLORS.get(mname, '#333333')
            lw  = 2.5 if _is_best_overall(mname) else 1.5
            ls  = '-'  if _is_best_overall(mname) else '--'
            ax.plot(xs_grid, m_curve, color=col, lw=lw, linestyle=ls, alpha=0.9)
        n_label = len(obs_c)
        ax.text(0.97, 0.97, f'$N$ = {n_label}',
                transform=ax.transAxes, ha='right', va='top', fontsize=8,
                style='italic', color='#333333',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                          edgecolor='#CCCCCC', linewidth=0.6, alpha=0.85))
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_xlabel('RT (s)', fontsize=9)
        ax.set_ylabel('Density', fontsize=9)
        ax.set_xlim(0, x_max)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(labelsize=8)

    # Legend
    leg_handles = [mpatches.Patch(facecolor='#BBBBBB', alpha=0.55, edgecolor='none')]
    leg_labels  = ['Observed']
    for mname in all_models:
        col = MODEL_COLORS.get(mname, '#555555')
        lw  = 2.4 if _is_best_overall(mname) else 1.5
        ls  = '-'  if _is_best_overall(mname) else '--'
        lbl = f'{_display(mname)}  (n best = {_n_best(mname)})'
        leg_handles.append(mlines.Line2D([], [], color=col, lw=lw, linestyle=ls))
        leg_labels.append(lbl)
    leg = ax_corr.legend(leg_handles, leg_labels, fontsize=8.0, frameon=False,
                          loc='upper right', handlelength=1.8, handletextpad=0.55,
                          borderpad=0.0, labelspacing=0.50)
    for t in leg.get_texts():
        t.set_color('#222222')

    sds      = np.arange(1, 6)
    rt_grid  = np.linspace(0.2, x_max * 0.9, 60)

    # Accuracy per SD
    ylim_acc = []
    if acc_obs_all:
        mo, ms = _sd_mean_sem(acc_obs_all)
        ylim_acc.append((mo, ms))
        ax_acc.errorbar(sds, mo, yerr=ms, fmt='o-', color='#222222', lw=2.0,
                        ms=7, capsize=3.5, capthick=1.2, elinewidth=1.2,
                        zorder=5, clip_on=False)
    for mname in all_models:
        if not acc_sim_all[mname]:
            continue
        mo, ms = _sd_mean_sem(acc_sim_all[mname])
        ylim_acc.append((mo, ms))
        col = MODEL_COLORS.get(mname, '#333333')
        lw  = 2.0 if _is_best_overall(mname) else 1.4
        ls  = '-'  if _is_best_overall(mname) else '--'
        ax_acc.errorbar(sds, mo, yerr=ms, fmt='s' + ls, color=col, lw=lw,
                        ms=6, capsize=3.5, capthick=1.0, elinewidth=1.0,
                        alpha=0.9, clip_on=False)
    ymin_ga, ymax_ga = _tight_ylim_padded(ylim_acc, rel_pad=0.10, lo_clip=0)
    ax_acc.set_ylim(ymin_ga, ymax_ga)
    ax_acc.set_xticks(sds)
    ax_acc.set_xlabel('Symbolic Distance', fontsize=9)
    ax_acc.set_ylabel('Accuracy (%)', fontsize=9)
    ax_acc.set_title('Accuracy per SD — mean±SEM', fontsize=10, fontweight='bold')
    ax_acc.spines[['top', 'right']].set_visible(False)
    ax_acc.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#DDDDDD', zorder=0)
    ax_acc.set_axisbelow(True)
    ax_acc.tick_params(labelsize=8)

    # Mean RT per SD
    ylim_rt = []
    if rt_obs_all:
        mo, ms = _sd_mean_sem(rt_obs_all)
        ylim_rt.append((mo, ms))
        ax_rt.errorbar(sds, mo, yerr=ms, fmt='o-', color='#222222', lw=2.0,
                       ms=7, capsize=3.5, capthick=1.2, elinewidth=1.2,
                       zorder=5, clip_on=False)
    for mname in all_models:
        if not rt_sim_all[mname]:
            continue
        mo, ms = _sd_mean_sem(rt_sim_all[mname])
        ylim_rt.append((mo, ms))
        col = MODEL_COLORS.get(mname, '#333333')
        lw  = 2.0 if _is_best_overall(mname) else 1.4
        ls  = '-'  if _is_best_overall(mname) else '--'
        ax_rt.errorbar(sds, mo, yerr=ms, fmt='s' + ls, color=col, lw=lw,
                       ms=6, capsize=3.5, capthick=1.0, elinewidth=1.0,
                       alpha=0.9, clip_on=False)
    ymin_gr, ymax_gr = _tight_ylim_padded(ylim_rt, rel_pad=0.12, lo_clip=0)
    ax_rt.set_ylim(ymin_gr, ymax_gr)
    ax_rt.set_xticks(sds)
    ax_rt.set_xlabel('Symbolic Distance', fontsize=9)
    ax_rt.set_ylabel('Mean RT (s)', fontsize=9)
    ax_rt.set_title('Mean RT per SD — mean±SEM', fontsize=10, fontweight='bold')
    ax_rt.spines[['top', 'right']].set_visible(False)
    ax_rt.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#DDDDDD', zorder=0)
    ax_rt.set_axisbelow(True)
    ax_rt.tick_params(labelsize=8)

    # CAF
    ylim_caf = []
    rg, mo, ms = _interp_mean_sem(caf_obs_all, rt_grid)
    if rg is not None:
        ax_caf.plot(rg, mo * 100, 'o-', color='#222222', lw=2.0, ms=6,
                    zorder=5, clip_on=False)
        ax_caf.fill_between(rg, (mo - ms) * 100, (mo + ms) * 100,
                             color='#222222', alpha=0.10)
        ylim_caf.append((mo * 100, ms * 100))
    for mname in all_models:
        if not caf_sim_all[mname]:
            continue
        rg, mm, ms2 = _interp_mean_sem(caf_sim_all[mname], rt_grid)
        if rg is None:
            continue
        col = MODEL_COLORS.get(mname, '#333333')
        lw  = 2.0 if _is_best_overall(mname) else 1.4
        ls  = '-'  if _is_best_overall(mname) else '--'
        ax_caf.plot(rg, mm * 100, marker='s', color=col, lw=lw, linestyle=ls,
                    ms=5, alpha=0.9, clip_on=False)
        ax_caf.fill_between(rg, (mm - ms2) * 100, (mm + ms2) * 100,
                             color=col, alpha=0.08)
        ylim_caf.append((mm * 100, ms2 * 100))
    ymin_gc, ymax_gc = _tight_ylim_padded(ylim_caf, rel_pad=0.10, lo_clip=0)
    ax_caf.set_ylim(ymin_gc, ymax_gc)
    ax_caf.axhline(50, color='#CCCCCC', lw=0.9, ls=':', zorder=1)
    ax_caf.set_xlabel('RT (s)', fontsize=9)
    ax_caf.set_ylabel('Accuracy (%)', fontsize=9)
    ax_caf.set_title('CAF — mean±SEM (median bins)', fontsize=10, fontweight='bold')
    ax_caf.spines[['top', 'right']].set_visible(False)
    ax_caf.yaxis.grid(True, linestyle=':', linewidth=0.5, color='#DDDDDD', zorder=0)
    ax_caf.set_axisbelow(True)
    ax_caf.tick_params(labelsize=8)

    fig.text(0.5, 0.02, f"N subjects = {n_subj}",
             ha='center', fontsize=9, color='#555555')

    plt.tight_layout()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    safe_fname = fname.replace(' ', '_').replace('/', '_').replace('\\', '_')
    fig.savefig(out_p / f"_{safe_fname}.png", dpi=150, bbox_inches='tight',
                facecolor='white')
    fig.savefig(out_p / f"_{safe_fname}.svg", format='svg', bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ group figure saved: _{safe_fname}.png + .svg")


# ================================================================
# SAVE / RELOAD FIGURE DATA AS JSON
# ================================================================

def _save_figure_data(label, df_subj, sim_per_model, aic_map,
                       best_model, out_dir):
    """Save observed + simulated data as JSON for later figure recreation."""
    data = {
        'label':      label,
        'best_model': best_model,
        'aic_map':    {k: float(v) for k, v in aic_map.items()},
        'observed':   {},
        'simulated':  {},
    }
    for sd in range(1, 6):
        obs_c = df_subj[(df_subj['symbolic_distance'] == sd) &
                        (df_subj['correct'] == 1)]['rt'].dropna().tolist()
        obs_e = df_subj[(df_subj['symbolic_distance'] == sd) &
                        (df_subj['correct'] == 0)]['rt'].dropna().tolist()
        data['observed'][str(sd)] = {'correct': obs_c, 'error': obs_e}
    for mname, sd_dict in sim_per_model.items():
        data['simulated'][mname] = {}
        for sd, arrs in sd_dict.items():
            data['simulated'][mname][str(sd)] = {
                'correct': np.asarray(arrs['correct']).tolist(),
                'error':   np.asarray(arrs['error']).tolist(),
            }
    safe     = label.replace('/', '_').replace('\\', '_')
    out_path = Path(out_dir) / f"{safe}_figdata.json"
    with open(out_path, 'w', encoding='utf-8') as fp:
        json.dump(data, fp, indent=2)
    print(f"    ✓ JSON saved: {out_path.name}")


def recreate_figure_from_json(json_path, out_dir=None):
    """Reload a previously saved JSON and regenerate the subject figure."""
    with open(json_path, 'r') as fp:
        data = json.load(fp)
    label      = data['label']
    aic_map    = data['aic_map']
    best_model = data.get('best_model', min(aic_map, key=aic_map.get))

    rows = []
    for sd_str, vals in data['observed'].items():
        sd = int(sd_str)
        for rt in vals['correct']:
            rows.append({'rt': rt, 'correct': 1, 'symbolic_distance': sd})
        for rt in vals['error']:
            rows.append({'rt': rt, 'correct': 0, 'symbolic_distance': sd})
    df_subj = pd.DataFrame(rows)

    sim_per_model = {}
    for mname, sd_dict in data['simulated'].items():
        sim_per_model[mname] = {}
        for sd_str, arrs in sd_dict.items():
            sim_per_model[mname][int(sd_str)] = {
                'correct': np.array(arrs['correct']),
                'error':   np.array(arrs['error']),
            }

    out = out_dir or str(Path(json_path).parent)
    print(f"Recreating figure: {label}")
    plot_subject_multimodel(label, df_subj, sim_per_model,
                             aic_map, best_model, out)


# ================================================================
# MAIN
# ================================================================

def _caf10_rows(subject_id, cond, df_subj, sim_per_model, n_bins=10):
    """
    CAF with n_bins equinumerous bins defined on the subject's OBSERVED RTs
    (same binning as the CAF analysis in the paper). Each model is evaluated
    on the same RT edges, after re-weighting its simulated trials by the
    observed number of trials per symbolic distance.
    Returns long-format rows: subject, condition, source, bin, accuracy.
    """
    rows  = []
    obs   = df_subj.dropna(subset=['rt'])
    if len(obs) < n_bins * 2:
        return rows
    edges = np.quantile(obs['rt'].values, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    b_obs = np.clip(np.digitize(obs['rt'].values, edges[1:-1]), 0, n_bins - 1)
    for b in range(n_bins):
        m = b_obs == b
        rows.append({'subject': subject_id, 'condition': cond, 'source': 'Observed',
                     'bin': b + 1, 'accuracy': obs['correct'].values[m].mean()
                     if m.any() else np.nan})
    n_sd = obs['symbolic_distance'].value_counts().to_dict()
    for mname, sd_dict in sim_per_model.items():
        acc_num = np.zeros(n_bins); acc_den = np.zeros(n_bins)
        for sd in range(1, 6):
            rc, re = sd_dict[sd]['correct'], sd_dict[sd]['error']
            tot = len(rc) + len(re)
            if tot == 0 or n_sd.get(sd, 0) == 0:
                continue
            w   = n_sd[sd] / tot                     # weight to observed SD mix
            for arr, corr in ((rc, 1.0), (re, 0.0)):
                if len(arr) == 0:
                    continue
                bb = np.clip(np.digitize(arr, edges[1:-1]), 0, n_bins - 1)
                cnt = np.bincount(bb, minlength=n_bins) * w
                acc_den += cnt
                acc_num += cnt * corr
        for b in range(n_bins):
            rows.append({'subject': subject_id, 'condition': cond, 'source': mname,
                         'bin': b + 1, 'accuracy': acc_num[b] / acc_den[b]
                         if acc_den[b] > 0 else np.nan})
    return rows


# ================================================================
# CORE ANALYSIS RUNNER  (called once per sub-group)
# ================================================================

def _run_analysis(df: pd.DataFrame,
                  model_factories: dict,
                  output_dir: Path,
                  group: str,
                  label_prefix: str = ""):
    """
    Run the full DDM pipeline (fit → export → plots) on *df* using
    *model_factories*, saving everything under *output_dir*.

    Parameters
    ----------
    df             : pre-loaded, IQR-filtered DataFrame
    model_factories: dict of {name: factory_fn} to fit
    output_dir     : root Path where results are saved
    group         : group tag used in filenames / delta-AIC logic
    label_prefix   : extra tag prepended to console messages
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Output directory: {output_dir}\n")

    tag = f"[{label_prefix}] " if label_prefix else ""

    # Record the number of retained trials for replication checks.
    df.groupby(['subject', 'condition']).size().rename('n_trials').reset_index().to_csv(
        output_dir / 'retained_trial_counts.csv', index=False)
    # --- Fitting ---
    results = fit_all_models_parallel(df, model_factories)
    print(f'{tag}Fitting done -> {len(results)} model fits')

    best = results.loc[
        results.groupby(['subject', 'condition'])['aic'].idxmin()
    ].reset_index(drop=True)

    model_param_names = {
        name: fac().get_model_parameter_names()
        for name, fac in model_factories.items()
    }

    # --- Export parameters per subject ---
    for subject_id, grp in results.groupby('subject'):
        out_sub = output_dir / subject_id
        out_sub.mkdir(exist_ok=True)
        rows = []
        for _, row in grp.iterrows():
            names = (list(row.get('param_names') or []) or
                     list(model_param_names.get(row['model'], [])))
            vals  = [float(p) for p in row['param_list']]
            rec   = dict(zip(names, vals))
            if 'intercept' in rec and 'slope' in rec:
                for sd in range(1, 6):
                    rec[f'drift{sd}'] = rec['intercept'] + rec['slope'] * sd
            rec.update({'subject': row['subject'], 'condition': row['condition'],
                        'model': row['model'], 'aic': row['aic']})
            rows.append(rec)
        pd.DataFrame(rows).to_excel(
            out_sub / f'{subject_id}_all_model_params_wide.xlsx', index=False)

    # --- Best-model params wide (all subjects) ---
    best_rows = []
    for _, row in best.iterrows():
        names = (list(row.get('param_names') or []) or
                 list(model_param_names.get(row['model'], [])))
        vals  = [float(p) for p in row['param_list']]
        rec   = dict(zip(names, vals))
        if 'intercept' in rec and 'slope' in rec:
            for sd in range(1, 6):
                rec[f'drift{sd}'] = rec['intercept'] + rec['slope'] * sd
        rec.update({'subject': row['subject'], 'condition': row['condition'],
                    'model': row['model'], 'aic': row['aic']})
        best_rows.append(rec)
    best_wide = pd.DataFrame(best_rows)

    tables_dir = output_dir / 'excels_all_subjects'
    tables_dir.mkdir(exist_ok=True)
    best_wide.to_excel(tables_dir / 'best_model_params_wide_all_subjects.xlsx',
                        index=False)

    # AIC comparison table
    aic_wide = results.pivot_table(
        index=['subject', 'condition'], columns='model', values='aic'
    ).reset_index()

    # Collapsing vs Collapsing + fast guesses
    if 'Collapsing' in aic_wide.columns and 'CollapsingGuess' in aic_wide.columns:
        aic_wide['delta_aic_CollGuess'] = (aic_wide['Collapsing'] -
                                            aic_wide['CollapsingGuess'])
        n_guess = int((aic_wide['delta_aic_CollGuess'] > 0).sum())
        print(f"  {tag}Collapsing vs Collapsing+FastGuess: "
              f"FastGuess has the lower AIC in {n_guess}/{len(aic_wide)} subjects")

    # Group-level comparison: AIC summed over subjects, n best (lowest AIC)
    model_cols = [m for m in model_factories if m in aic_wide.columns]
    best_col   = aic_wide[model_cols].idxmin(axis=1)
    grp_rows   = []
    for m in model_cols:
        grp_rows.append({'model': m, 'display_name': _display(m),
                         'sum_AIC': aic_wide[m].sum(),
                         'n_best': int((best_col == m).sum())})
    grp = pd.DataFrame(grp_rows)
    grp['delta_sum_AIC_vs_best'] = grp['sum_AIC'] - grp['sum_AIC'].min()
    grp.sort_values('sum_AIC').to_excel(
        tables_dir / f"{label_prefix.upper() or group.upper()}_group_model_comparison.xlsx",
        index=False)
    print(f"\n  {tag}Group-level comparison (summed AIC):")
    print(grp.sort_values('sum_AIC')[['display_name', 'sum_AIC',
                                      'delta_sum_AIC_vs_best',
                                      'n_best']].to_string(index=False))

    g_tag = label_prefix.upper() if label_prefix else group.upper()
    best_wide.merge(aic_wide, on=['subject', 'condition'], how='left').to_excel(
        tables_dir / f"{g_tag}_best_model_params_with_all_aics.xlsx", index=False
    )
    aic_wide.to_excel(
        tables_dir / f"{g_tag}_AIC_comparison_all_models.xlsx", index=False
    )

    # --- Figure data JSON + subject plots ---
    print("\n" + "=" * 60)
    print(f"{tag}Saving figure data JSON + subject plots...")
    print("=" * 60)

    fig_dir = output_dir / 'figure'
    fig_dir.mkdir(exist_ok=True)

    caf_rows = []

    for subject_id in results['subject'].unique():
        res_sub = results[results['subject'] == subject_id]
        df_sub  = df[df['subject'] == subject_id]

        for cond in res_sub['condition'].unique():
            res_cond   = res_sub[res_sub['condition'] == cond]
            aic_map_s  = res_cond.set_index('model')['aic'].to_dict()
            best_model = res_cond.loc[res_cond['aic'].idxmin(), 'model']

            print(f"\n{tag}[{subject_id} | {cond}]  best={_display(best_model)}")


            # Simulate all models
            sim_per_model = {}
            for mname, factory in model_factories.items():
                row_m = res_cond[res_cond['model'] == mname]
                if row_m.empty:
                    continue
                mdl = factory()
                mdl.set_model_parameters(row_m.iloc[0]['param_list'])
                sim_per_model[mname] = {}
                for sd in range(1, 6):
                    rc, re = _simulate_model(mdl, sd)
                    sim_per_model[mname][sd] = {'correct': rc, 'error': re}
                print(f"  -> {_display(mname)} simulated")

            fig_label = (f"{subject_id}_{cond}"
                         if not group.startswith('monkey') else subject_id)

            _save_figure_data(fig_label, df_sub, sim_per_model,
                               aic_map_s, best_model, fig_dir)

            plot_subject_multimodel(fig_label, df_sub, sim_per_model,
                                     aic_map_s, best_model, fig_dir)

            caf_rows.extend(_caf10_rows(subject_id, cond, df_sub, sim_per_model))

    # --- CAF predictive check (10 equinumerous bins, as in the paper) ---
    if caf_rows:
        caf_long = pd.DataFrame(caf_rows)
        caf_long.to_excel(tables_dir / f"{g_tag}_CAF10_observed_vs_models_per_subject.xlsx",
                          index=False)
        caf_grp = (caf_long.groupby(['source', 'bin'])['accuracy']
                   .agg(['mean', 'sem']).reset_index())
        caf_grp['source'] = caf_grp['source'].map(lambda m: _display(m))
        caf_grp.pivot(index='bin', columns='source', values='mean').to_excel(
            tables_dir / f"{g_tag}_CAF10_group_mean.xlsx")
        print(f"\n  {tag}CAF (10 bins) — group mean accuracy, bins 1-3:")
        print(caf_grp[caf_grp['bin'] <= 3].pivot(index='bin', columns='source',
                                                  values='mean').round(3).to_string())

    # --- Group summary figure ---
    print("\n" + "=" * 60 + f"\n{tag}Group summary figure...\n" + "=" * 60)
    plot_group_summary(df, results, model_factories, fig_dir,
                        fig_title=f"RT Distribution — Group Average ({g_tag})",
                        fname="00_group_summary")


# ================================================================
# COMMAND-LINE ENTRY POINT
# ================================================================

def main():
    global N_JOBS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        help="Directory containing adults, children and monkeys folders")
    parser.add_argument("--group", choices=["all", "adults", "children",
                        "children-fe", "children-nfe", "monkeys", "monkey1", "monkey2"],
                        default="all", help="Group(s) to fit; default: all")
    parser.add_argument("--output-dir", type=Path,
                        help="New, empty results directory (default: timestamped sibling of input folders)")
    parser.add_argument("--jobs", type=int, default=N_JOBS,
                        help="Number of parallel fitting workers")
    args = parser.parse_args()
    if args.data_root is None:
        entered = input("Path to the research data folder: ").strip().strip('"')
        if not entered:
            parser.error("Provide --data-root or enter the path when prompted.")
        args.data_root = Path(entered)
    root = args.data_root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"Data directory not found: {root}")
    if args.jobs == 0:
        parser.error("--jobs must be nonzero")
    N_JOBS = args.jobs
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output_dir or root / f"ddm_replication_{stamp}").expanduser().resolve()
    # Do not place results in an input directory or overwrite a previous run.
    inputs = [root / name for name in ("adults", "children", "monkeys")]
    if output == root or any(output == path or path in output.parents for path in inputs):
        parser.error("Choose an output directory outside the input group folders.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    print(f"Replication outputs will be written to: {output}")
    metadata = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in
                     ("pyddm", "numpy", "pandas", "scipy", "matplotlib", "joblib", "openpyxl", "xlrd")},
        "group": args.group, "workers": N_JOBS,
        "dt": 0.01, "dx": 0.01, "T_dur": T_MAX, "simulation_trials_per_sd": N_SIM,
        "loss": "LossRobustLikelihood",
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    child_root = root / "children" / "all_subjects_behavioral"
    jobs = [
        ("adults", root / "adults" / "all_subjects_behavioral", BASE_MODEL_FACTORIES),
        ("children-nfe", child_root / "non fast errors subjects or session", BASE_MODEL_FACTORIES),
        ("children-fe", child_root / "fast errors subjects or session", CHILDREN_FE_MODEL_FACTORIES),
        ("monkey1", root / "monkeys" / "monkey1", BASE_MODEL_FACTORIES),
        ("monkey2", root / "monkeys" / "monkey2", BASE_MODEL_FACTORIES),
    ]
    selected = {
        "all": {item[0] for item in jobs},
        "children": {"children-fe", "children-nfe"},
        "monkeys": {"monkey1", "monkey2"},
    }.get(args.group, {args.group})
    for group, path, factories in jobs:
        if group not in selected:
            continue
        print(f"\n=== {group}: {len(factories)} model variants ===")
        if group.startswith("monkey"):
            df = load_no_delay_data(str(path), group, MONKEY_COLUMNS, rt_scale=1000)
        else:
            df = load_data(str(path), group, HUMAN_COLUMNS)
        print(f"Loaded {len(df)} trials from {df['subject'].nunique()} subjects/sessions")
        _run_analysis(df, factories, output / group, group=group, label_prefix=group)

    print(f"\nReplication complete: {output}")


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    main()
