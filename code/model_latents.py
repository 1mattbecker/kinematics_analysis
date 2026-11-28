"""
model_latents.py — per-trial latents of the behavioural-model fits (Q values, choice kernel, RPE).

The functions of ``kin_07_value_encoding`` §3, moved here so ``kin_09`` can use them; ``kin_07``
still carries its own copies. Fits come from the AIND analysis database through
``aind_analysis_arch_result_access.get_mle_model_fitting`` (imported when a fit is fetched); the
trial tables are the library batch's ``trials.parquet`` (Code Ocean only).

Contents
--------
:data:`AGENT_ALIAS`, :func:`parse_session_id`, :func:`fetch_model_latents`,
:func:`attach_model_latents_to_trials`, :func:`derive_value_latents`, :func:`load_session_trials`,
:func:`build_trial_latents`, :func:`add_previous_trial_rpe`
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from kin_utils import KINEMATICS_ROOT

# The agent kin_07 fits against; every latent is this agent's, not a model-averaged quantity.
AGENT_ALIAS = "QLearning_L2F1_CKfull_softmax"

EPS = 1e-10  # floor for chosen_prob before taking a log


def _get_mle_model_fitting():
    """``get_mle_model_fitting``, from the current module or the deprecated han_pipeline shim."""
    try:
        from aind_analysis_arch_result_access.df_mle_model_fitting import get_mle_model_fitting
    except ImportError:                                     # pragma: no cover - older package
        from aind_analysis_arch_result_access.han_pipeline import get_mle_model_fitting
    return get_mle_model_fitting


def parse_session_id(session):
    """Split a session folder name into subject id and session date.

    Parameters
    ----------
    session : str
        Session name like ``behavior_716325_2024-05-31_10-31-14``.

    Returns
    -------
    tuple of (str, str)
        ``(subject_id, session_date)``.

    Raises
    ------
    ValueError
        If the name does not match the expected pattern.
    """
    match = re.match(r"behavior_(\d+)_(\d{4}-\d{2}-\d{2})", session)
    if match is None:
        raise ValueError("Unrecognised session name: {}".format(session))
    return match.group(1), match.group(2)


def fetch_model_latents(session, agent_alias=AGENT_ALIAS):
    """Fetch one session's MLE fit for a single agent and return its latents.

    Parameters
    ----------
    session : str
        Session folder name.
    agent_alias : str
        Model agent to select from the returned fit table.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.Series) or (None, None)
        ``(model_latents, fit_row)`` where ``model_latents`` is the
        ``pd.json_normalize`` of the fit's ``latent_variables`` (one row, columns
        ``q_value`` / ``choice_kernel`` / ``choice_prob`` / ``rpe``) and
        ``fit_row`` is the full record (carrying ``n_trials``,
        ``prediction_accuracy``, ``params``). ``(None, None)`` when the session
        has no records, or none for this agent.
    """
    get_mle_model_fitting = _get_mle_model_fitting()
    subject_id, session_date = parse_session_id(session)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models_df = get_mle_model_fitting(subject_id=subject_id, session_date=session_date)

    if models_df is None or len(models_df) == 0:
        return None, None
    fit = models_df[models_df["agent_alias"] == agent_alias]
    if len(fit) == 0:
        return None, None

    fit_row = fit.iloc[0]
    if fit_row.get("latent_variables") is None:
        return None, fit_row
    return pd.json_normalize(fit["latent_variables"]), fit_row


def attach_model_latents_to_trials(df_trials, model_latents):
    """Attach model latent variables to a session's trial table.

    The latents are indexed by the trials the model was fit on. Which trials those
    are is not documented by the upstream API, so this checks the fit length against
    both candidates — the responded trials (``animal_response`` in {0, 1}) and all
    trials — and records which one matched in a ``latent_index_mode`` column.

    Parameters
    ----------
    df_trials : pandas.DataFrame
        Trial-level table, indexed by trial number, with an ``animal_response``
        column (0 = left, 1 = right, other = ignored).
    model_latents : pandas.DataFrame
        One-row frame from ``pd.json_normalize(fit["latent_variables"])`` with
        ``q_value``, ``choice_kernel``, ``choice_prob`` and ``rpe`` columns.

    Returns
    -------
    pandas.DataFrame
        Copy of ``df_trials`` with ``L_prob``, ``R_prob``, ``L_value``,
        ``R_value``, ``L_kernel``, ``R_kernel``, ``rpe`` and a constant
        ``latent_index_mode`` ("responded" or "all") column added.

    Raises
    ------
    ValueError
        If the latent arrays disagree with each other in length, or if their
        length matches neither the responded-trial count nor the trial count.

    Notes
    -----
    Row order within each ``(2, N)`` array is taken to be ``[left, right]``;
    ``kin_07`` §3.5 validates that against the fit's ``prediction_accuracy``.
    """
    df_trials = df_trials.copy()
    responded_idx = df_trials.index[df_trials["animal_response"].isin([0, 1])]

    q_values = np.asarray(model_latents["q_value"].iloc[0], dtype=float)
    ck_values = np.asarray(model_latents["choice_kernel"].iloc[0], dtype=float)
    cp_values = np.asarray(model_latents["choice_prob"].iloc[0], dtype=float)
    rpe_values = np.asarray(model_latents["rpe"].iloc[0], dtype=float)

    # q_value and choice_kernel carry one extra column: the post-session update
    # after the last trial's outcome. Trim it.
    n_fit = cp_values.shape[1]
    q_values = q_values[:, :n_fit]
    ck_values = ck_values[:, :n_fit]
    if len(rpe_values) != n_fit or q_values.shape[1] != n_fit or ck_values.shape[1] != n_fit:
        raise ValueError(
            "Latent arrays disagree: choice_prob={}, q_value={}, choice_kernel={}, "
            "rpe={}".format(n_fit, q_values.shape[1], ck_values.shape[1], len(rpe_values)))

    if len(responded_idx) == n_fit:
        target_idx, mode = responded_idx, "responded"
    elif len(df_trials) == n_fit:
        target_idx, mode = df_trials.index, "all"
    else:
        raise ValueError(
            "Latent length {} matches neither the responded trials ({}) nor all "
            "trials ({}).".format(n_fit, len(responded_idx), len(df_trials)))

    for col in ["L_prob", "R_prob", "L_value", "R_value", "L_kernel", "R_kernel", "rpe"]:
        df_trials[col] = np.nan

    df_trials.loc[target_idx, "L_prob"] = cp_values[0]
    df_trials.loc[target_idx, "R_prob"] = cp_values[1]
    df_trials.loc[target_idx, "L_value"] = q_values[0]
    df_trials.loc[target_idx, "R_value"] = q_values[1]
    df_trials.loc[target_idx, "L_kernel"] = ck_values[0]
    df_trials.loc[target_idx, "R_kernel"] = ck_values[1]
    df_trials.loc[target_idx, "rpe"] = rpe_values
    df_trials["latent_index_mode"] = mode
    return df_trials


def derive_value_latents(df_trials, eps=EPS):
    """Derive ``q_diff``, ``q_sum``, ``q_diff_c``, ``chosen_prob`` and ``log_likelihood``.

    Parameters
    ----------
    df_trials : pandas.DataFrame
        Output of :func:`attach_model_latents_to_trials`, carrying ``L_value`` /
        ``R_value`` / ``L_prob`` / ``R_prob`` and ``animal_response``.
    eps : float
        Floor for ``chosen_prob`` before the log.

    Returns
    -------
    pandas.DataFrame
        Copy with the derived columns added. Rows where the animal did not respond
        keep NaN in the choice-dependent columns.
    """
    out = df_trials.copy()

    # Signed value asymmetry, RIGHT minus LEFT.
    out["q_diff"] = out["R_value"] - out["L_value"]

    # Total value available this trial.
    out["q_sum"] = out["R_value"] + out["L_value"]

    chose_right = out["animal_response"] == 1
    chose_left = out["animal_response"] == 0

    # Chosen minus unchosen value.
    out["q_diff_c"] = np.nan
    out.loc[chose_right, "q_diff_c"] = out.loc[chose_right, "R_value"] - out.loc[chose_right, "L_value"]
    out.loc[chose_left, "q_diff_c"] = out.loc[chose_left, "L_value"] - out.loc[chose_left, "R_value"]

    # Model probability of the choice actually made.
    out["chosen_prob"] = np.nan
    out.loc[chose_right, "chosen_prob"] = out.loc[chose_right, "R_prob"]
    out.loc[chose_left, "chosen_prob"] = out.loc[chose_left, "L_prob"]
    out["chosen_prob"] = out["chosen_prob"].clip(lower=eps, upper=1.0)
    out["log_likelihood"] = np.log(out["chosen_prob"])
    return out


def load_session_trials(session, session_dir: Path = KINEMATICS_ROOT):
    """Read a session's ``trials.parquet``, indexed by trial number; None when absent.

    Parameters
    ----------
    session : str
        Session folder name.
    session_dir : pathlib.Path
        Root holding one subdirectory per session (the library batch).
    """
    path = Path(session_dir) / session / "trials.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path).set_index("trial").rename_axis(None)


def build_trial_latents(sessions, agent_alias=AGENT_ALIAS, verbose=True,
                        session_dir: Path = KINEMATICS_ROOT, drop_reward_before_choice=True):
    """Fetch, attach and derive model latents for every session that has them.

    Parameters
    ----------
    sessions : sequence of str
        Session folder names to attempt.
    agent_alias : str
        Model agent to use for every session.
    verbose : bool
        Print a per-session status line.
    session_dir : pathlib.Path
        Root of the per-session trial tables.
    drop_reward_before_choice : bool
        Drop trials data-utils flags as an earned reward timed before the choice (as ``kin_07``
        does). Pass False to keep every trial, e.g. to compute lagged values on the complete
        table and exclude those trials afterwards.

    Returns
    -------
    tuple of (pandas.DataFrame, pandas.DataFrame)
        ``(trial_latents, coverage)``. ``trial_latents`` is the concatenation of
        every successful session's trial table with latents attached, carrying
        ``session`` and ``trial`` columns. ``coverage`` is one row per attempted
        session with a ``status`` ("ok", "no_trials", "no_fit", "error"), the
        fit's ``n_trials`` and ``prediction_accuracy``, and the
        ``latent_index_mode`` that matched.
    """
    frames, rows = [], []
    for session in sessions:
        df_trials = load_session_trials(session, session_dir)
        if df_trials is None:
            rows.append((session, "no_trials", "", np.nan, np.nan, ""))
            continue

        model_latents, fit_row = fetch_model_latents(session, agent_alias)
        if model_latents is None:
            rows.append((session, "no_fit", "", np.nan, np.nan, ""))
            continue

        try:
            trials = attach_model_latents_to_trials(df_trials, model_latents)
        except ValueError as err:
            rows.append((session, "error", str(err), float(fit_row["n_trials"]), np.nan, ""))
            continue

        trials = derive_value_latents(trials)
        # Earned rewards timed before the choice (2025 sessions, 1-5 per session) are mislabeled
        # outcomes. Dropped after the latents are attached, which index the trials the model was fit on.
        if drop_reward_before_choice and "reward_before_choice" in trials:
            trials = trials[~trials["reward_before_choice"].fillna(False).astype(bool)]
        trials["session"] = session
        trials["trial"] = trials.index
        frames.append(trials)
        rows.append((session, "ok", "", float(fit_row["n_trials"]),
                     float(fit_row.get("prediction_accuracy", np.nan)),
                     trials["latent_index_mode"].iloc[0]))
        if verbose:
            print("  {}: {} trials, mode={}".format(
                session, len(trials), trials["latent_index_mode"].iloc[0]))

    coverage = pd.DataFrame(rows, columns=["session", "status", "note", "n_trials",
                                           "prediction_accuracy", "latent_index_mode"])
    trial_latents = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return trial_latents, coverage


def add_previous_trial_rpe(trial_latents, session_col="session", trial_col="trial"):
    """Add the previous trial's RPE (``rpe_prev``), NaN on each session's first trial.

    Apply to the complete per-session trial table, before merging onto movement- or
    trial-level kinematics: shifting after rows were dropped reaches further back than one trial.
    """
    out = trial_latents.sort_values([session_col, trial_col]).copy()
    out["rpe_prev"] = out.groupby(session_col)["rpe"].shift(1)
    return out
