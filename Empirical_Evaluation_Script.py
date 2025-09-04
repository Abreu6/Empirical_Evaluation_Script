import pandas as pd
import numpy as np
from scipy.stats import ks_2samp, chisquare
import unicodedata

# ----------------------------------------
#  funcoes para lidar com o problema das datas ( ajuda no parsing/normalização y)
# ----------------------------------------

def strip_accents(text):
    if pd.isna(text):
        return text
    return ''.join(ch for ch in unicodedata.normalize('NFD', str(text)) if unicodedata.category(ch) != 'Mn')

def normalize_text_series(ser):
    ser = ser.astype(str).str.strip().str.lower().apply(strip_accents)
    ser = ser.str.replace(r"\s+", " ", regex=True)
    return ser

def to_datetime_pt(series):
    # 1) tenta DD/MM/YYYY  
    s1 = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")
    # 2) fallback: dayfirst=True (apanha outros formatos PT), ou ISO
    s2 = pd.to_datetime(series, dayfirst=True, errors="coerce")
    s = s1.fillna(s2)
    return s



# ----------------------------------------
# Step 1: Load Datasets (real and syntheticc )
# ----------------------------------------

def load_datasets(real_path, synth_path):
    real_df = pd.read_csv(real_path, sep=";", engine="python")
    synth_df = pd.read_csv(synth_path, sep=";", engine="python")
    
    #checkar as colunas de ambos os datasets
    print("Real dataset columns:", list(real_df.columns))
    print("Synthetic dataset columns:", list(synth_df.columns))
    return real_df, synth_df



# ----------------------------------------
# Step 2: Date Restriction Checker
# ----------------------------------------

# recebe um df, 2 colunas e um operador de comparacao 
def compare_dates(df, col1, col2, comparison=">="):
    result = {"restriction": f"{col1} {comparison} {col2}"}
    if col1 not in df.columns or col2 not in df.columns:
        result["error"] = f"Column(s) not found: {col1}, {col2}"
        return result

    # trabalhar numa cópia, converter usando formato PT e ignorar NAs nas comparações
    tmp = df[[col1, col2]].copy()
    tmp[col1] = to_datetime_pt(tmp[col1])
    tmp[col2] = to_datetime_pt(tmp[col2])
    mask = tmp[col1].notna() & tmp[col2].notna()
    if mask.sum() == 0:
        result.update({
            "total_rows": len(df),
            "rows_compared": 0,
            "ignored_rows_na": len(df),
            "valid_rows": 0,
            "invalid_rows": 0,
            "valid_percentage": 0.0
        })
        return result

    a, b = tmp.loc[mask, col1], tmp.loc[mask, col2]
    operators = {
        ">":  a >  b,
        ">=": a >= b,
        "<":  a <  b,
        "<=": a <= b,
        "==": a == b,
    }
    if comparison not in operators:
        result["error"] = f"Unsupported operator: {comparison}"
        return result

    valid = operators[comparison]
    
    # aplica o operador escolhido;  dicionário
    valid_rows = int(valid.sum())
    total_compared = int(mask.sum())
    invalid_rows = total_compared - valid_rows
    result.update({
        "total_rows": len(df),
        "rows_compared": total_compared,
        "ignored_rows_na": int((~mask).sum()),
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "valid_percentage": round((valid_rows / total_compared) * 100, 2)
    })
    return result


# ----------------------------------------
# Kolmogorov–Smirnov Test - Explicacao(net)
# ----------------------------------------
# This function uses the Kolmogorov–Smirnov (KS) test to compare the distributions
# of a numerical column between the real and synthetic datasets.
#
# The KS test answers the question: "Do these two samples come from the same distribution?"
#
# It returns:
#   - KS statistic (D): the maximum difference between the cumulative distributions.
#       • Values close to 0 → distributions are very similar.
#       • Values closer to 1 → distributions are very different.
#
#   - p-value: probability that the difference is due to chance.
#       • p > 0.05 → we fail to reject H0 → Distributions are considered similar.
#       • p <= 0.05 → we reject H0 → Distributions are significantly different.
#
# In this context, we use it to validate whether the synthetic data preserves
# the statistical characteristics of the real dataset.



# ----------------------------------------
# Step 3: Distribution Comparison - Colunas Numéricas 
# ----------------------------------------

def compare_column_distributions(real_df, synth_df, columns):
    results = {}
    for col in columns:
        #garantir que a coluna existe em ambos os datasets
        if col not in real_df.columns or col not in synth_df.columns:
            results[col] = {"error": "Column not found"}
            continue
        real_data = pd.to_numeric(real_df[col], errors="coerce").dropna()
        synth_data = pd.to_numeric(synth_df[col], errors="coerce").dropna()
        try:
            #aplicar Kolomogorov-Smirnov
            if len(real_data) == 0 or len(synth_data) == 0:
                results[col] = {
                    "error": "No comparable numeric data (non-NA) for KS",
                    "n_real": int(len(real_data)),
                    "n_synth": int(len(synth_data))
                }
                continue
            stat, p_value = ks_2samp(real_data, synth_data)
            results[col] = {
                "ks_statistic": round(stat, 4),
                "p_value": round(p_value, 5),
                "distribution_match": p_value > 0.05,
                "n_real": int(len(real_data)),
                "n_synth": int(len(synth_data))
            }
        except Exception as e:
            results[col] = {"error": str(e)}
    return results
# Retorna estatística KS, p-value e um boolean distribution_match (p>0.05).


# ----------------------------------------
# Step 4: Distribution Comparison - Categóricas 
# ----------------------------------------

def compare_categorical_distributions(real_df, synth_df, column, top_n=10):
    if column not in real_df.columns or column not in synth_df.columns:
        return {"error": "Column not found"}

    # calcular frequências relativas
    real_counts = real_df[column].astype(str).value_counts()
    synth_counts = synth_df[column].astype(str).value_counts()

    # Top-N do real e bucket "__OTHER__" para fechar as somas
    top_idx = real_counts.head(top_n).index.tolist()

    def split_counts(counts, top):
        top_part = counts.reindex(top, fill_value=0)
        other = counts[~counts.index.isin(top)].sum()
        top_part["__OTHER__"] = other
        return top_part

    real_split = split_counts(real_counts, top_idx)
    synth_split = split_counts(synth_counts, top_idx)

    f_exp = real_split.values.astype(float)
    f_obs = synth_split.reindex(real_split.index).values.astype(float)

    try:
        stat, p = chisquare(f_obs=f_obs, f_exp=f_exp)
        return {
            "real_top_values": (real_split / real_split.sum()).to_dict(),
            "synth_top_values": (synth_split / synth_split.sum()).to_dict(),
            "chi2_statistic": round(stat, 4),
            "p_value": round(p, 5),
            "distribution_match": p > 0.05
        }
    except Exception as e:
        return {"error": str(e)}


# ----------------------------------------
# Step 5: Datas -> Derived Attributes 
# ----------------------------------------

def add_derived_columns(df):
    df["DTA_NASCIMENTO"] = to_datetime_pt(df.get("DTA_NASCIMENTO"))
    df["DTA_EPISODIO"] = to_datetime_pt(df.get("DTA_EPISODIO"))
    df["DTA_ALTA_ADMIN"] = to_datetime_pt(df.get("DTA_ALTA_ADMIN"))
    df["IDADE"] = ((df["DTA_EPISODIO"] - df["DTA_NASCIMENTO"]).dt.days // 365).astype("Int64")
    df["DURACAO_EPI"] = (df["DTA_ALTA_ADMIN"] - df["DTA_EPISODIO"]).dt.days.astype("Int64")
    return df



# ----------------------------------------
# Step 6: Static Field Consistency
# ----------------------------------------

def check_static_field_consistency(df, group_col, static_fields):
    violations = {}
    grouped = df.groupby(group_col)
    for field in static_fields:
        inconsistent_ids = grouped[field].nunique()[lambda x: x > 1].index.tolist()
        violations[field] = {
            "total_inconsistent_patients": len(inconsistent_ids),
            "inconsistent_ids_sample": inconsistent_ids[:5]
        }
    return violations

# ----------------------------------------
# Step 7: Death Date Anomaly Check
# ----------------------------------------

def analyze_death_distribution(df, column="DTA_OBITO"):
    if column not in df.columns:
        return {"error": f"{column} not found"}
    dates = to_datetime_pt(df[column]).dropna()
    repeated = dates.value_counts()[lambda x: x > 1]
    return {
        "total_death_records": len(dates),
        "unique_dates": dates.nunique(),
        "top_repeated_dates": repeated.head(5).to_dict()
    }




#------------------------------------------
#-----------------------------------------
# ----------------------------------------
# Main Pipeline
# ----------------------------------------

def main():
    real_path = "real_dataset.csv"  #colocar o dataset real que queremos como input
    synth_path = "synthetic_dataset.csv" #colocar o dataset sintético que queremos avaliar


    real_df, synth_df = load_datasets(real_path, synth_path)

    real_df = add_derived_columns(real_df)
    synth_df = add_derived_columns(synth_df)

    print("\n Date restrictions....")
    date_checks = [
        ("DTA_EPISODIO", "DTA_ALTA_ADMIN", "<="),
        ("DTA_EPISODIO", "DTA_OBITO", "<="),
        ("DTA_EPISODIO", "DTA_ANALISE", "<="),
        ("DTA_EPISODIO", "DTA_EXAME", "<="),
        #  birth date before death date (apenas quando há óbito)
        ("DTA_NASCIMENTO", "DTA_OBITO", "<="),
    ]
    
    
    for col1, col2, op in date_checks:
        result = compare_dates(synth_df, col1, col2, op)
        if "error" in result:
            print(f" - {result['restriction']}:  ERROR - {result['error']}")
        else:
            print(f" - {result['restriction']}:  {result['valid_percentage']}% valid ({result['invalid_rows']} violations) "
                  f"[compared={result.get('rows_compared', 'NA')}, ignored_na={result.get('ignored_rows_na','NA')}]")


    print("\n  Numerical distributions (KS test)...")
    numeric_cols = ["IDADE", "DURACAO_EPI"]
    dist_results = compare_column_distributions(real_df, synth_df, numeric_cols)
    for col, res in dist_results.items():
        if "error" in res:
            print(f" - {col}:  ERROR - {res['error']} (n_real={res.get('n_real','?')}, n_synth={res.get('n_synth','?')})")
        else:
            match = " Match" if res["distribution_match"] else "❌ Mismatch"
            print(f" - {col}: KS={res['ks_statistic']} | p={res['p_value']} --> {match} "
                  f"(n_real={res.get('n_real')}, n_synth={res.get('n_synth')})")



    print("\n Categorical distribution (diagnosis codes)...")
    cat_result = compare_categorical_distributions(real_df, synth_df, column="COD_DIAGNOSTICO")
    if "error" in cat_result:
        print(f" - COD_DIAGNOSTICO:  ERROR - {cat_result['error']}")
    else:
        match = " Match" if cat_result["distribution_match"] else "❌ Mismatch"
        print(f" - COD_DIAGNOSTICO: χ²={cat_result['chi2_statistic']} | p={cat_result['p_value']} --> {match}")



    print("\n Static field consistency per patient...")
    static_fields = ["DTA_NASCIMENTO", "DTA_OBITO", "GENERO", "CONCELHO"]
    consistency_results = check_static_field_consistency(synth_df, "DOENTE_ID", static_fields)
    for field, res in consistency_results.items():
        print(f" - {field}: {res['total_inconsistent_patients']} patients inconsistent")

    print("\n  Death date distribution...")
    death_stats = analyze_death_distribution(synth_df)
    if "error" in death_stats:
        print(f" - ERROR - {death_stats['error']}")
    else:
        print(f" - Unique DTA_OBITO dates: {death_stats['unique_dates']} (Repeated: {len(death_stats['top_repeated_dates'])})")


# ----------------------------------------
# Run it
# ----------------------------------------

if __name__ == "__main__":
    main()

