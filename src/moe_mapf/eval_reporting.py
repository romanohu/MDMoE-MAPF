from __future__ import annotations

import pandas as pd


_OFFICIAL_METRIC_COLUMNS = (
    "attempts",
    "successes",
    "CSR",
    "mean_SoC",
    "mean_goal_fraction",
    "mean_normalized_SoC",
    "mean_official_makespan",
    "solved_count",
    "mean_sum_of_costs_subopt",
    "mean_makespan_subopt",
    "mean_elapsed_sec_all",
    "mean_elapsed_sec_solved",
)


def summarize_official(
    instances: pd.DataFrame,
    group_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Summarize official suite metrics by the requested dimensions."""
    empty = pd.DataFrame(columns=[*group_columns, *_OFFICIAL_METRIC_COLUMNS])
    if instances.empty:
        return empty

    records: list[dict[str, object]] = []
    for key, group in instances.groupby(list(group_columns), sort=False):
        solved = group.loc[group["solved"]]
        record = dict(zip(group_columns, key if isinstance(key, tuple) else (key,)))
        record.update(
            attempts=len(group),
            successes=int(group["solved"].sum()),
            CSR=float(group["CSR"].mean()),
            mean_SoC=float(group["SoC"].mean()),
            mean_goal_fraction=float(group["goal_fraction"].mean()),
            mean_normalized_SoC=float(group["normalized_SoC"].mean()),
            mean_official_makespan=float(group["official_makespan"].mean()),
            solved_count=len(solved),
            mean_sum_of_costs_subopt=solved["sum_of_costs_subopt"].mean(),
            mean_makespan_subopt=solved["makespan_subopt"].mean(),
            mean_elapsed_sec_all=group["elapsed_sec"].mean(),
            mean_elapsed_sec_solved=solved["elapsed_sec"].mean(),
        )
        records.append(record)

    return (
        pd.DataFrame(records, columns=empty.columns)
        .sort_values(list(group_columns), kind="stable")
        .reset_index(drop=True)
    )
