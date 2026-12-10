"""Consolidates the real-data results (results_real/<METHOD>/idXXX.txt) into one xlsx.

For each of the 9 preprocessing conditions of the study (experiment_real.study_conditions:
standard/Yeo-Johnson x PCA 2/5 x whitening, plus z-score without PCA) and each metric
(ARI, NMI, FR and the fuzzy FARI, FJaccard and FSilhouette), prints and saves a table of
values (dataset x method) and a table of ranks per dataset (1 = best) with the mean rank of
every method. Only the datasets for which every method has all 9 conditions and every metric
are kept (the fuzzy silhouette, an internal index undefined for a single-cluster partition,
is not required: its tables keep the datasets where every method has it), so the comparison is always made on the same datasets.

Then, on the per-dataset means over the conditions (statistical_tests.py, the same tests as
analysis_synthetic.py), for every metric: Friedman test, and each proposed method against
every other one with the Wilcoxon signed-rank test (Holm), wins/ties/losses with the sign
test and the Bayesian signed-rank test.

Critical-difference diagrams (Friedman with Holm over the metrics + Nemenyi) are drawn per
condition, never pooled over conditions: one image per condition with a panel per metric, on
a list of datasets given by --cd-datasets (default: the complete datasets without
categorical variables).

Usage:
    python analysis_real.py                    # reads results_real/ next to this file
    python analysis_real.py --dir other_folder
    python analysis_real.py --proposed RMFCM Auto_RMFCM --methods FCM GK ... RMFCM Auto_RMFCM
    python analysis_real.py --datasets 1 2 3   # only these dataset ids in the whole analysis
    python analysis_real.py --cd-datasets all  # CD figures on every complete dataset
    python analysis_real.py --cd-datasets 1 2 3   # CD figures on these dataset ids
The workbook is saved as <folder>/results_analysis.xlsx, one table per sheet, and the
critical-difference figures as <folder>/cd/cd_<tag>_P<k>.png (tag: continuous, all or selected).
"""
import argparse
import ast
import re
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import statistical_tests as st

try:
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
except ImportError as exc:
    raise SystemExit(
        "The openpyxl library is needed to write the XLSX file. "
        "Install it with: pip install openpyxl"
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DIR = SCRIPT_DIR / "results_real"
OUTPUT_FILE = "results_analysis.xlsx"
CD_DIR = "cd"   # critical-difference figures, <folder>/cd/cd_<tag>_P<k>.png
FILE_PATTERN = "id[0-9][0-9][0-9].txt"

METRICS = {
    "mean_ari": "ARI",
    "mean_nmi": "NMI",
    "mean_fr": "FR",
    "mean_fari": "FARI",
    "mean_fjaccard": "FJaccard",
    "mean_fsilhouette": "FSilhouette",
}
# Internal index, undefined when a partition has a single cluster: it does not decide which
# datasets are complete, and each of its tables keeps the datasets where every method has it.
INTERNAL_METRICS = {"mean_fsilhouette"}
EXTERNAL_METRICS = [m for m in METRICS if m not in INTERNAL_METRICS]

SCALERS = ("standard", "yeojohnson")
VARIANCES = (2, 5)
WHITENS = (False, True)
# "none" = all the variables, without PCA (condition 9 of the study).
NO_PCA = "none"
EXPECTED_CONDITIONS = list(product(SCALERS, VARIANCES, WHITENS)) + [("standard", NO_PCA, False)]
N_CONDITIONS = len(EXPECTED_CONDITIONS)



def normalize_scaler(value):
    if value is None or pd.isna(value):
        return None
    text = re.sub(r"[^a-z0-9]", "", str(value).strip().lower())
    if text in {"standard", "standardscaler", "std"}:
        return "standard"
    if text in {"yeojohnson", "powertransformer", "power"}:
        return "yeojohnson"
    return None



def normalize_variance(value):
    if value is None or pd.isna(value):
        return None
    if str(value).strip().lower() in {"none", "nopca", "no_pca"}:
        return NO_PCA
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number in (2.0, 5.0):
        return int(number)
    return None



def normalize_whiten(value):
    if value is None or pd.isna(value):
        return None

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        if int(value) == 1:
            return True
        if int(value) == 0:
            return False

    if isinstance(value, (float, np.floating)):
        if float(value) == 1.0:
            return True
        if float(value) == 0.0:
            return False

    # Also accepts the Portuguese yes/no ("sim", "nao"/"não") of older files.
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "sim", "t"}:
        return True
    if text in {"false", "0", "no", "nao", "não", "f"}:
        return False
    return None



def condition_from_parts(scaler, variance, whiten):
    condition = (
        normalize_scaler(scaler),
        normalize_variance(variance),
        normalize_whiten(whiten),
    )
    if condition in EXPECTED_CONDITIONS:
        return condition
    return None



def parse_dict_condition(obj):
    normalized = {
        re.sub(r"[^a-z0-9]", "", str(k).lower()): v
        for k, v in obj.items()
    }

    scaler = None
    variance = None
    whiten = None

    for key in ("scaler", "scalers", "scale", "scaling"):
        if key in normalized:
            scaler = normalized[key]
            break

    for key in ("variance", "variances", "var", "pca", "components", "ncomponents"):
        if key in normalized:
            variance = normalized[key]
            break

    for key in ("whiten", "whitens", "whitening"):
        if key in normalized:
            whiten = normalized[key]
            break

    return condition_from_parts(scaler, variance, whiten)



def parse_text_condition(value):
    text = str(value).strip()
    lower = text.lower()

    try:
        parsed = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, dict):
        condition = parse_dict_condition(parsed)
        if condition is not None:
            return condition

    if isinstance(parsed, (list, tuple)) and len(parsed) >= 3:
        condition = condition_from_parts(parsed[0], parsed[1], parsed[2])
        if condition is not None:
            return condition

    compact = re.sub(r"[^a-z0-9]", "", lower)
    if "yeojohnson" in compact:
        scaler = "yeojohnson"
    elif "standard" in lower:
        scaler = "standard"
    else:
        scaler = None

    variance = None
    if re.search(r"(?:variance|var|pca|components)\s*[=:._\- ]*\s*none(?![a-z])", lower):
        variance = NO_PCA
    variance_patterns = [
        r"(?:variance|variances|var|pca|components|ncomponents)\s*[=:._\- ]*\s*([25])(?:\D|$)",
        r"(?:variance|variances|var|pca|components|ncomponents)([25])(?:\D|$)",
    ]
    for pattern in variance_patterns if variance is None else []:
        match = re.search(pattern, lower)
        if match:
            variance = int(match.group(1))
            break

    if variance is None:
        numbers = [int(x) for x in re.findall(r"(?<!\d)([25])(?!\d)", lower)]
        numbers = list(dict.fromkeys(numbers))
        if len(numbers) == 1:
            variance = numbers[0]

    whiten = None
    whiten_match = re.search(
        r"whiten(?:ing|s)?\s*[=:._\- ]*\s*(true|false|1|0|yes|no|sim|nao|não|t|f)(?:\D|$)",
        lower,
    )
    if whiten_match:
        whiten = normalize_whiten(whiten_match.group(1))
    else:
        bool_tokens = re.findall(r"(?<![a-z])(true|false)(?![a-z])", lower)
        bool_tokens = list(dict.fromkeys(bool_tokens))
        if len(bool_tokens) == 1:
            whiten = normalize_whiten(bool_tokens[0])

    return condition_from_parts(scaler, variance, whiten)



def parse_condition_series(series):
    values = series.dropna()

    numeric = pd.to_numeric(values, errors="coerce")
    if len(values) > 0 and numeric.notna().all():
        unique = set(int(x) for x in numeric.unique() if float(x).is_integer())

        if unique == set(range(N_CONDITIONS)):
            mapping = {i: EXPECTED_CONDITIONS[i] for i in range(N_CONDITIONS)}
            return series.map(
                lambda x: mapping.get(int(float(x))) if pd.notna(x) else None
            )

        if unique == set(range(1, N_CONDITIONS + 1)):
            mapping = {i + 1: EXPECTED_CONDITIONS[i] for i in range(N_CONDITIONS)}
            return series.map(
                lambda x: mapping.get(int(float(x))) if pd.notna(x) else None
            )

    return series.map(lambda x: parse_text_condition(x) if pd.notna(x) else None)



def algorithm_directories(results_dir):
    directories = []

    for child in sorted(results_dir.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if any(child.rglob(FILE_PATTERN)):
            directories.append(child)

    if not directories:
        raise FileNotFoundError(
            f"No algorithm subfolder with '{FILE_PATTERN}' was found in {results_dir}"
        )

    return directories



def load_results(results_dir):
    frames = []
    algorithms = []
    total_files = 0

    for algorithm_dir in algorithm_directories(results_dir):
        algorithm = algorithm_dir.name
        files = sorted(algorithm_dir.rglob(FILE_PATTERN))

        if not files:
            continue

        algorithms.append(algorithm)

        for file in files:
            frame = pd.read_csv(file, sep="\t")
            frame["algorithm"] = algorithm
            frame["source_file"] = str(file.relative_to(results_dir))
            frames.append(frame)
            total_files += 1

    if not frames:
        raise FileNotFoundError(f"No result file was loaded from {results_dir}")

    df = pd.concat(frames, ignore_index=True, sort=False)
    algorithms = sorted(set(algorithms), key=str.lower)

    return df, algorithms, total_files



def prepare_results(df):
    required = {"id", "dataset", "condition"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"Required columns are missing: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    missing_metrics = [metric for metric in METRICS if metric not in df.columns]
    if missing_metrics:
        raise ValueError(f"Required metrics are missing: {missing_metrics}")

    out = df.copy()
    out["_dataset_key"] = out["id"].astype(str)
    out["_condition"] = parse_condition_series(out["condition"])

    invalid = out["_condition"].isna()
    if invalid.any():
        invalid_values = (
            out.loc[invalid, "condition"]
            .drop_duplicates()
            .astype(str)
            .tolist()
        )
        print("\nValues of 'condition' that could not be parsed:")
        for value in invalid_values[:50]:
            print(f"  - {value}")
        if len(invalid_values) > 50:
            print(f"  ... and {len(invalid_values) - 50} more value(s)")
        raise ValueError(
            "Not every value of the 'condition' column could be parsed. "
            "The problematic values were printed above."
        )

    out["_scaler"] = out["_condition"].map(lambda x: x[0])
    out["_variance"] = out["_condition"].map(lambda x: x[1])
    out["_whiten"] = out["_condition"].map(lambda x: x[2])

    for metric in METRICS:
        out[metric] = pd.to_numeric(out[metric], errors="coerce")

    found_conditions = set(out["_condition"].dropna().tolist())

    print("\nConditions considered:")
    for i, condition in enumerate(EXPECTED_CONDITIONS, start=1):
        scaler, variance, whiten = condition
        status = "OK" if condition in found_conditions else "MISSING"
        print(
            f"  {i}. scaler={scaler} | pca={variance} | whiten={whiten} [{status}]"
        )

    return out



def aggregate_repetitions(df):
    group_cols = [
        "_dataset_key",
        "dataset",
        "algorithm",
        "_scaler",
        "_variance",
        "_whiten",
    ]

    aggregated = (
        df.groupby(group_cols, as_index=False, dropna=False, sort=False)[list(METRICS)]
        .mean()
    )

    aggregated["_condition"] = list(
        zip(
            aggregated["_scaler"],
            aggregated["_variance"],
            aggregated["_whiten"],
        )
    )

    return aggregated



def build_dataset_labels(df):
    pairs = df[["_dataset_key", "dataset"]].drop_duplicates()

    name_counts = pairs.groupby("dataset")["_dataset_key"].nunique()
    duplicated_names = set(name_counts[name_counts > 1].index)

    labels = {}
    for key, name in pairs.itertuples(index=False, name=None):
        labels[key] = f"{name} [id={key}]" if name in duplicated_names else str(name)

    return labels



def dataset_sort_key(value):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))



def complete_datasets(aggregated, algorithms):
    eligible = []
    all_dataset_keys = sorted(
        aggregated["_dataset_key"].drop_duplicates().tolist(),
        key=dataset_sort_key,
    )

    for dataset_key in all_dataset_keys:
        sub = aggregated[aggregated["_dataset_key"] == dataset_key]
        complete = True

        for algorithm in algorithms:
            alg_sub = sub[sub["algorithm"] == algorithm]

            if set(alg_sub["_condition"]) != set(EXPECTED_CONDITIONS):
                complete = False
                break

            if len(alg_sub) != len(EXPECTED_CONDITIONS):
                complete = False
                break

            if alg_sub[EXTERNAL_METRICS].isna().any().any():
                complete = False
                break

        if complete:
            eligible.append(dataset_key)

    return eligible



def print_completeness_summary(aggregated, algorithms, eligible, dataset_labels):
    all_keys = sorted(
        aggregated["_dataset_key"].drop_duplicates().tolist(),
        key=dataset_sort_key,
    )
    eligible_set = set(eligible)
    excluded = [key for key in all_keys if key not in eligible_set]

    print("\n=== COMPLETENESS CHECK ===")
    print(f"Algorithms found ({len(algorithms)}): {', '.join(algorithms)}")
    print(f"Datasets found: {len(all_keys)}")
    print(f"Datasets kept: {len(eligible)}")
    print(f"Datasets discarded: {len(excluded)}")

    if excluded:
        print(
            "\nDatasets discarded because at least one algorithm does not have "
            f"a complete result in the {N_CONDITIONS} conditions for every metric:"
        )
        for key in excluded:
            print(f"  - {dataset_labels.get(key, key)}")



def pivot_metric(sub, metric, algorithms, dataset_order, dataset_labels):
    pivot = sub.pivot(index="_dataset_key", columns="algorithm", values=metric)
    pivot = pivot.reindex(index=dataset_order, columns=algorithms)

    if metric in INTERNAL_METRICS:
        pivot = pivot.dropna()
    elif pivot.isna().any().any():
        missing = pivot.isna().stack()
        missing = missing[missing]
        raise RuntimeError(
            "An incomplete comparison was found after the global filter. "
            f"Missing cells: {list(missing.index)[:10]}"
        )

    pivot.index = [dataset_labels[key] for key in pivot.index]
    pivot.index.name = "dataset"
    pivot.columns.name = None

    return pivot



def format_value_terminal(x):
    return f"{x:.4f}"



def format_rank_terminal(x):
    if pd.isna(x):
        return "-"
    if float(x).is_integer():
        return f"{x:.0f}"
    return f"{x:.2f}"



def safe_sheet_name(condition_id, metric_label, table_type):
    suffix = "VAL" if table_type == "VALUES" else "RANK"
    return f"C{condition_id:02d}_{metric_label}_{suffix}"



def write_table_sheet(
    writer,
    table,
    condition_id,
    scaler,
    variance,
    whiten,
    metric_label,
    table_type,
):
    sheet_name = safe_sheet_name(condition_id, metric_label, table_type)

    export = table.copy()
    export.insert(0, "dataset", export.index)
    export = export.reset_index(drop=True)
    export.to_excel(writer, sheet_name=sheet_name, index=False, startrow=4)

    ws = writer.book[sheet_name]
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B6"

    ws["A1"] = f"Condition {condition_id}/{N_CONDITIONS}"
    ws["A2"] = f"scaler={scaler} | pca={variance} | whiten={whiten}"
    ws["A3"] = (
        f"{metric_label} - Values"
        if table_type == "VALUES"
        else f"{metric_label} - Rank per dataset (1 = best)"
    )

    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"].font = Font(italic=True, size=11)
    ws["A3"].font = Font(bold=True, size=11)

    header_row = 5
    first_data_row = 6
    last_row = ws.max_row
    last_col = ws.max_column

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    header_font = Font(bold=True)
    thin_gray = Side(style="thin", color="D9D9D9")
    bottom_border = Border(bottom=thin_gray)

    for cell in ws[header_row]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = bottom_border

    ws.auto_filter.ref = f"A{header_row}:{get_column_letter(last_col)}{last_row}"

    ws.column_dimensions["A"].width = 34
    for col_idx in range(2, last_col + 1):
        width = max(12, min(22, len(str(ws.cell(header_row, col_idx).value)) + 3))
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    number_format = "0.0000" if table_type == "VALUES" else "0.00"

    for row in ws.iter_rows(
        min_row=first_data_row,
        max_row=last_row,
        min_col=2,
        max_col=last_col,
    ):
        for cell in row:
            if isinstance(cell.value, (int, float)) and not isinstance(cell.value, bool):
                cell.number_format = number_format
            cell.alignment = Alignment(horizontal="center", vertical="center")

    for row_idx in range(first_data_row, last_row + 1):
        ws.cell(row_idx, 1).alignment = Alignment(horizontal="left", vertical="center")

    if table_type == "RANKING" and last_row >= first_data_row:
        if ws.cell(last_row, 1).value == "MEAN_RANK":
            for cell in ws[last_row]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="FFF2CC")



def analyze_print_and_save(
    aggregated,
    algorithms,
    eligible,
    dataset_labels,
    output_path,
    proposed=(),
    cd_datasets=None,
    cd_tag="all",
):
    dataset_order = sorted(eligible, key=dataset_sort_key)
    filtered = aggregated[aggregated["_dataset_key"].isin(eligible)].copy()

    print("\n=== ANALYSIS PER CONDITION ===")

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for condition_id, (scaler, variance, whiten) in enumerate(
            EXPECTED_CONDITIONS,
            start=1,
        ):
            condition_sub = filtered[
                (filtered["_scaler"] == scaler)
                & (filtered["_variance"] == variance)
                & (filtered["_whiten"] == whiten)
            ]

            print("\n" + "=" * 100)
            print(
                f"CONDITION {condition_id}/{N_CONDITIONS}: "
                f"scaler={scaler} | pca={variance} | whiten={whiten}"
            )
            print("=" * 100)

            for metric, metric_label in METRICS.items():
                values = pivot_metric(
                    condition_sub,
                    metric,
                    algorithms,
                    dataset_order,
                    dataset_labels,
                )

                ranks = values.rank(axis=1, ascending=False, method="average")
                mean_rank = ranks.mean(axis=0)
                ranks_with_mean = ranks.copy()
                ranks_with_mean.loc["MEAN_RANK"] = mean_rank

                print(f"\n--- {metric_label}: VALUES ---")
                print(values.to_string(float_format=format_value_terminal))

                print(f"\n--- {metric_label}: RANK PER DATASET (1 = best) ---")
                print(ranks_with_mean.to_string(float_format=format_rank_terminal))

                write_table_sheet(
                    writer,
                    values,
                    condition_id,
                    scaler,
                    variance,
                    whiten,
                    metric_label,
                    "VALUES",
                )

                write_table_sheet(
                    writer,
                    ranks_with_mean,
                    condition_id,
                    scaler,
                    variance,
                    whiten,
                    metric_label,
                    "RANKING",
                )

        write_statistics(writer, filtered, algorithms, dataset_order, dataset_labels, proposed)

    if cd_datasets is not None:
        write_cd_figures(filtered, algorithms, cd_datasets, Path(output_path).parent / CD_DIR, cd_tag)


def datasets_without_categorical(ids):
    """The dataset ids, among `ids`, without categorical variables in the raw data of the registry."""
    import contextlib
    import io
    import datasets_real
    import experiment_real_datasets_parallel as edp
    paths = edp.local_cache_paths()
    keep = []
    for i in ids:
        i = int(i)
        with contextlib.redirect_stdout(io.StringIO()):
            raw = datasets_real._RAW_CACHE.get(i) or edp.load_raw(i, paths.get(i, (None, 0))[0])
        datasets_real._RAW_CACHE[i] = raw
        cat = raw[1]
        if cat is None or cat.shape[1] == 0:
            keep.append(str(i))
    return keep


def write_cd_figures(filtered, algorithms, datasets, out_dir, tag="all"):
    """One critical-difference figure per preprocessing condition (never pooled over conditions),
    with one panel per metric, on the given dataset ids: <out_dir>/cd_<tag>_P<k>.png."""
    if len(algorithms) not in st.NEMENYI_Q:
        print(f"No CD figures: the Nemenyi table covers 2-10 methods, not {len(algorithms)}.")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    sub = filtered[filtered["_dataset_key"].isin(datasets)]
    print("\n" + "=" * 100)
    print(f"CRITICAL-DIFFERENCE DIAGRAMS PER CONDITION ({sub['_dataset_key'].nunique()} datasets, tag '{tag}')")
    print("=" * 100)
    for condition_id, (scaler, variance, whiten) in enumerate(EXPECTED_CONDITIONS, start=1):
        cond = sub[(sub["_scaler"] == scaler) & (sub["_variance"] == variance) & (sub["_whiten"] == whiten)]
        tables = {label: cond.pivot(index="_dataset_key", columns="algorithm", values=metric)
                  .reindex(columns=algorithms) for metric, label in METRICS.items()}
        path = out_dir / f"cd_{tag}_P{condition_id}.png"
        res = st.cd_figure(tables, path)
        print(f"P{condition_id} (scaler={scaler} | pca={variance} | whiten={whiten}): " + "; ".join(
            f"{m} N={n} p_Holm={p:.3g}" for m, (n, _, p, _, _) in res.items()) + f" -> {path.name}")


def write_statistics(writer, filtered, algorithms, dataset_order, dataset_labels, proposed):
    """Friedman per metric and the pairwise tests of the proposed methods, on the per-dataset
    means over the conditions (the CD diagrams are drawn per condition by write_cd_figures)."""
    print("\n" + "=" * 100)
    print("STATISTICAL COMPARISON (per-dataset means over the conditions)")
    print("=" * 100)
    k = len(algorithms)
    summary, pairwise = [], []
    for metric, metric_label in METRICS.items():
        table = (filtered.groupby(["_dataset_key", "algorithm"])[metric].mean().unstack()
                 .reindex(index=dataset_order, columns=algorithms))
        if metric in INTERNAL_METRICS:
            # only datasets where every method has the index in every condition
            has_nan = filtered.groupby("_dataset_key")[metric].apply(lambda v: v.isna().any())
            table = table[~has_nan.reindex(table.index).fillna(True).astype(bool)]
        N = len(table)
        ranks = st.mean_ranks(table)
        stat, p = st.friedman(table)
        row = {"metric": metric_label, "N": N, "chi2_F": stat, "p": p}
        if k in st.NEMENYI_Q:
            row["CD"] = st.nemenyi_cd(k, N)
        row.update({f"rank_{a}": ranks[a] for a in algorithms})
        summary.append(row)
        print(f"\n--- {metric_label}: mean ranks (Friedman chi2 = {stat:.1f}, p = {p:.3g}) ---")
        print(ranks.sort_values().to_string(float_format=format_rank_terminal))
        if proposed:
            pc = st.pairwise_comparisons(table, proposed, algorithms)
            pc.insert(0, "metric", metric_label)
            pairwise.append(pc)
    pd.DataFrame(summary).to_excel(writer, sheet_name="STATS_FRIEDMAN", index=False)
    if pairwise:
        report = pd.concat(pairwise, ignore_index=True)
        report["p_wilcoxon_holm"] = st.holm(report["p_wilcoxon"])
        report["p_sign_holm"] = st.holm(report["p_sign"])
        report.to_excel(writer, sheet_name="STATS_PAIRWISE", index=False)
        print("\n--- Pairwise tests (wins/ties/losses, Wilcoxon Holm, Bayesian P) ---")
        print(report[["metric", "proposed", "other", "delta", "wins", "ties", "losses", "p_wilcoxon_holm",
                      "P_proposed", "P_equivalent", "P_other"]].to_string(index=False, float_format="%.3f"))



def main():
    parser = argparse.ArgumentParser(
        description=(
            "Analyze ARI, NMI, FR, FARI, FJaccard and FSilhouette in results_real/<algorithm>/, "
            f"using exactly the {N_CONDITIONS} preprocessing conditions."
        )
    )
    parser.add_argument(
        "--dir",
        default=str(DEFAULT_DIR),
        help="results_real folder (default: results_real next to this script)",
    )
    parser.add_argument("--methods", nargs="+", default=None,
                        help="methods (folders) to analyze. Default: every folder found.")
    parser.add_argument("--proposed", nargs="+", default=["RMFCM", "Auto_RMFCM"],
                        help="methods compared with every other one in the pairwise tests.")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="only these dataset ids (e.g. the datasets without categorical variables).")
    parser.add_argument("--cd-datasets", nargs="+", default=["continuous"],
                        help="datasets of the critical-difference figures (one per condition): dataset ids, "
                             "'continuous' (the complete datasets without categorical variables, default), "
                             "'all' (every complete dataset) or 'none' (no figures).")
    args = parser.parse_args()

    results_dir = Path(args.dir).resolve()
    if not results_dir.exists():
        raise SystemExit(f"Folder not found: {results_dir}")

    df, algorithms, total_files = load_results(results_dir)
    if args.methods:
        algorithms = [a for a in args.methods if a in algorithms]
        df = df[df["algorithm"].isin(algorithms)]
    if args.datasets:
        df = df[df["id"].astype(str).isin([str(int(i)) for i in args.datasets])]

    print(f"Folder analyzed: {results_dir}")
    print(f"Files loaded: {total_files}")
    print("Conditions read only from the 'condition' column.")

    df = prepare_results(df)
    aggregated = aggregate_repetitions(df)
    dataset_labels = build_dataset_labels(aggregated)
    eligible = complete_datasets(aggregated, algorithms)

    print_completeness_summary(
        aggregated,
        algorithms,
        eligible,
        dataset_labels,
    )

    if not eligible:
        raise SystemExit(
            "No dataset has complete results for every algorithm "
            f"in the {N_CONDITIONS} conditions and every metric."
        )

    output_path = results_dir / OUTPUT_FILE

    choice = [str(v).lower() for v in args.cd_datasets]
    if choice == ["none"]:
        cd_datasets, cd_tag = None, None
    elif choice == ["all"]:
        cd_datasets, cd_tag = list(eligible), "all"
    elif choice == ["continuous"]:
        cd_datasets, cd_tag = datasets_without_categorical(eligible), "continuous"
    else:
        cd_datasets = [str(int(i)) for i in args.cd_datasets if str(int(i)) in set(eligible)]
        cd_tag = "selected"

    analyze_print_and_save(
        aggregated,
        algorithms,
        eligible,
        dataset_labels,
        output_path,
        [p for p in args.proposed if p in algorithms],
        cd_datasets,
        cd_tag,
    )

    print("\n" + "=" * 100)
    print(f"XLSX file saved to: {output_path}")
    print("Each table was saved in its own sheet.")
    print("The values are stored as numbers, so a spreadsheet shows them in its own number format.")
    print("=" * 100)


if __name__ == "__main__":
    main()
