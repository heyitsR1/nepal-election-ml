"""Metrics, baseline rules, slice analysis and drift (PSI).

train.py calls these. They can also be used on their own from the notebooks.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config

# ---------- metrics ----------


def top1_seat_accuracy(df, scores):
    """Share of seats where the highest-scoring candidate is the real winner.
    The raw ECN files list the winner first in every seat, so breaking ties by row order
    would quietly cheat. When several candidates tie for the top score we count the
    expected hit rate of a random pick among them instead."""
    tmp = df[[config.GROUP_COL, config.TARGET]].copy()
    tmp["score"] = np.asarray(scores, dtype=float)
    seat_max = tmp.groupby(config.GROUP_COL)["score"].transform("max")
    top = tmp[np.isclose(tmp["score"], seat_max)]
    per_seat = top.groupby(config.GROUP_COL)[config.TARGET].mean()  # winners among tied / number tied
    return float(per_seat.mean())


def metrics_at_threshold(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    flagged = np.asarray(scores) >= threshold
    true_pos = int((flagged & (y_true == 1)).sum())
    n_flagged = int(flagged.sum())
    return {
        "n_flagged": n_flagged,
        "precision": true_pos / n_flagged if n_flagged else 0.0,
        "recall": true_pos / int(y_true.sum()) if y_true.sum() else 0.0,
    }


def all_metrics(df, scores, threshold):
    """Every number we report for one set of scores. Never plain accuracy:
    93% of candidates lose, so 'nobody wins' is already 93% accurate."""
    y = df[config.TARGET].values
    out = {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(scores)) > 1 else 0.5,
        "top1_seat_acc": top1_seat_accuracy(df, scores),
        "prevalence": float(y.mean()),
    }
    out.update(metrics_at_threshold(y, scores, threshold))
    return out


def pick_threshold(df, scores):
    """Operating point: flag as many candidates as there are seats.
    One flag per seat on average matches how a real election works (one winner per seat),
    and it is chosen on out-of-fold training predictions, never on the test set."""
    n_seats = df[config.GROUP_COL].nunique()
    return float(np.sort(np.asarray(scores))[::-1][n_seats - 1])


def swing_list(df, scores, party, capacity=config.CAMPAIGN_CAPACITY_SEATS):
    """The campaign office's list: its own candidates with win probability in the swing band.
    If more seats qualify than the office can support, keep the ones closest to a coin flip."""
    tmp = df.copy()
    tmp["p_win"] = scores
    mine = tmp[(tmp["party_group"] == party)
               & (tmp["p_win"] >= config.SWING_LOW) & (tmp["p_win"] <= config.SWING_HIGH)].copy()
    mine["distance_from_coinflip"] = (mine["p_win"] - 0.45).abs()
    return mine.sort_values("distance_from_coinflip").head(capacity)


def seat_table(df, scores):
    """One row per seat: the favourite, the runner-up and the gap between them.
    A seat is a swing seat when the top two are within config.SWING_GAP of each other."""
    tmp = df.copy()
    tmp["p_win"] = np.asarray(scores, dtype=float)
    tmp = tmp.sort_values([config.GROUP_COL, "p_win"], ascending=[True, False])
    first = tmp.groupby(config.GROUP_COL).nth(0).set_index(config.GROUP_COL)
    second = tmp.groupby(config.GROUP_COL).nth(1).set_index(config.GROUP_COL)
    out = pd.DataFrame({
        "favourite_party": first["party_group"],
        "p_favourite": first["p_win"],
        "favourite_won": first[config.TARGET],
        "runner_up_party": second["party_group"],
        "p_runner_up": second["p_win"],
        "runner_up_won": second[config.TARGET],
    })
    out["gap"] = out["p_favourite"] - out["p_runner_up"]
    out["swing"] = out["gap"] < config.SWING_GAP
    return out.reset_index()


def swing_summary(df, scores):
    """For each big party: how many seats land in the swing band, and how many of those it really won."""
    rows = []
    for party in ["congress", "uml", "maoist", "rsp", "rpp", "madhesh"]:
        sl = swing_list(df, scores, party)
        rows.append({
            "party": party,
            "candidates": int((df["party_group"] == party).sum()),
            "swing_seats": len(sl),
            "won_in_swing": int(sl[config.TARGET].sum()),
            "swing_win_rate": float(sl[config.TARGET].mean()) if len(sl) else np.nan,
            "mean_p_in_swing": float(sl["p_win"].mean()) if len(sl) else np.nan,
        })
    return pd.DataFrame(rows)


# ---------- baselines ----------


def score_constant(df):
    return np.zeros(len(df))


def score_rule_a(df):
    """Rule A: anyone from Congress, UML or Maoist wins."""
    return df["party_group"].isin(config.MAJOR_PARTIES).astype(float).values


def score_rule_b(df):
    """Rule B: in each seat pick the Congress candidate, else UML, else Maoist. One pick per seat."""
    order = {"congress": 3, "uml": 2, "maoist": 1}
    priority = df["party_group"].map(order).fillna(0)
    best = priority.groupby(df[config.GROUP_COL]).transform("max")
    return ((priority == best) & (priority > 0)).astype(float).values


# ---------- slices ----------


def age_band(age):
    return pd.cut(age, bins=[0, 39, 49, 59, 120], labels=["25-39", "40-49", "50-59", "60+"]).astype(str)


def party_type(group):
    if group in config.MAJOR_PARTIES:
        return "established (NC/UML/Maoist)"
    if group == "independent":
        return "independent"
    return "other party"


def slice_table(df, scores, threshold):
    tmp = df.copy()
    tmp["p_win"] = scores
    tmp["flag"] = (tmp["p_win"] >= threshold).astype(int)
    tmp["age_band"] = age_band(tmp["age"])
    tmp["party_type"] = tmp["party_group"].map(party_type)
    rows = []
    for col in ["province", "gender", "party_type", "age_band"]:
        for value, part in tmp.groupby(col):
            winners = int(part[config.TARGET].sum())
            has_both = 0 < winners < len(part)
            hits = int((part["flag"] & part[config.TARGET]).sum())
            rows.append({
                "slice": col,
                "value": value,
                "candidates": len(part),
                "winners": winners,
                "pr_auc": float(average_precision_score(part[config.TARGET], part["p_win"])) if has_both else np.nan,
                "recall": hits / winners if winners else np.nan,
                "precision": hits / part["flag"].sum() if part["flag"].sum() else np.nan,
                "mean_p_win": float(part["p_win"].mean()),
                "real_win_rate": winners / len(part),
            })
    return pd.DataFrame(rows)


# ---------- drift ----------


def psi(expected, actual, bins=10):
    """Population Stability Index. Numbers are binned on the reference deciles,
    categories are compared share by share. Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 shifted."""
    expected = pd.Series(expected).dropna()
    actual = pd.Series(actual).dropna()
    if expected.dtype.kind in "if" and expected.nunique() > 10:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e_share = pd.cut(expected, edges).value_counts(normalize=True).sort_index()
        a_share = pd.cut(actual, edges).value_counts(normalize=True).sort_index()
    else:
        cats = sorted(set(expected.astype(str)) | set(actual.astype(str)))
        e_share = expected.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
        a_share = actual.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0)
    e_share = e_share.values + 1e-4  # avoid log(0) for a brand-new category
    a_share = a_share.values + 1e-4
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def psi_table(reference, current, columns):
    rows = [{"feature": c, "psi": psi(reference[c], current[c])} for c in columns]
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    out["status"] = pd.cut(out["psi"], [-1, 0.1, 0.25, 99], labels=["stable", "watch", "shifted"]).astype(str)
    return out
