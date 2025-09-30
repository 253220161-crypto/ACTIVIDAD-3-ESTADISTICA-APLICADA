


# -*- coding: utf-8 -*-
"""
Pipeline simplificado: limpieza y reprocesamiento de datos
Incluye:
- 10 técnicas de limpieza y transformación
- Evidencias en Excel (una hoja por técnica)
- Exportación de datasets limpio y codificado
NO genera informe Word

Uso:
    # Sin parámetros (usa 'insurance.csv' por defecto si existe en el cwd):
    python Estadístico_Act3.py

    # Con parámetros:
    python Estadístico_Act3.py --input datos.csv --sep ';' --outdir resultados
"""

import os
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from difflib import get_close_matches

# =========================
# Utilidades
# =========================
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def numeric_cols(df: pd.DataFrame):
    return df.select_dtypes(include=[np.number]).columns.tolist()

def categorical_cols(df: pd.DataFrame):
    return df.select_dtypes(include=["object", "category"]).columns.tolist()

def read_input(input_path: str, sep: str = ",") -> pd.DataFrame:
    """
    Lee CSV o Excel según extensión. Para CSV asume UTF-8-SIG para máxima compatibilidad.
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(input_path)
    elif ext in (".csv", ".txt"):
        return pd.read_csv(input_path, sep=sep, skipinitialspace=True, encoding="utf-8-sig")
    else:
        raise ValueError(f"Formato no soportado: {ext}. Use CSV o Excel.")

# =========================
# Técnicas
# =========================
def remove_duplicates(df: pd.DataFrame):
    dup_count = int(df.duplicated().sum())
    df2 = df.drop_duplicates().reset_index(drop=True)
    return df2, {"duplicados": dup_count, "shape_antes": str(df.shape), "shape_despues": str(df2.shape)}

def convert_dtypes(df: pd.DataFrame):
    before = df.dtypes.astype(str)
    df2 = df.copy()

    # Limpieza básica de texto
    for c in df2.columns:
        if df2[c].dtype == object:
            df2[c] = df2[c].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    # Intento de conversión a numérico si >=60% es parseable
    for c in df2.columns:
        if df2[c].dtype == object:
            try_num = pd.to_numeric(df2[c], errors="coerce")
            if try_num.notna().mean() >= 0.6:
                df2[c] = try_num

    # Resto a categoría
    for c in df2.columns:
        if df2[c].dtype == object:
            df2[c] = df2[c].astype("category")

    after = df2.dtypes.astype(str)
    return df2, {"tipos_antes": before, "tipos_despues": after}

def fix_typos(df: pd.DataFrame, sim_threshold: float = 0.88, max_unique: int = 50):
    df2 = df.copy()
    corrections = {}
    for c in categorical_cols(df2):
        vc = df2[c].value_counts(dropna=False)
        if len(vc) == 0 or len(vc) > max_unique:
            continue
        mapping = {}
        base_values = [str(x) for x in vc.index]
        for val in base_values:
            close = get_close_matches(val, base_values, cutoff=sim_threshold)
            for alt in close:
                mapping[alt] = val
        before_vals = df2[c].astype(str)
        df2[c] = df2[c].map(lambda x: mapping.get(str(x), x))
        changed = (before_vals != df2[c].astype(str)).sum()
        if changed > 0:
            corrections[c] = {"cambios": int(changed), "mapeos_detectados": len(mapping)}
    return df2, {"correcciones": corrections}

def impute_missing(df: pd.DataFrame):
    miss_before = df.isna().sum()
    df2 = df.copy()
    for c in df2.columns:
        if df2[c].isna().any():
            if pd.api.types.is_numeric_dtype(df2[c]):
                df2[c].fillna(df2[c].median(), inplace=True)
            else:
                mode = df2[c].mode()
                fill = mode.iloc[0] if not mode.empty else "DESCONOCIDO"
                df2[c].fillna(fill, inplace=True)
    miss_after = df2.isna().sum()
    return df2, {"faltantes_antes": miss_before, "faltantes_despues": miss_after}

def handle_outliers(df: pd.DataFrame, whisker: float = 1.5):
    df2 = df.copy()
    info = []
    for c in numeric_cols(df2):
        series = df2[c].dropna()
        if series.empty:
            continue
        q1, q3 = np.percentile(series, [25, 75]); iqr = q3 - q1
        low, high = q1 - whisker*iqr, q3 + whisker*iqr
        below = int((df2[c] < low).sum())
        above = int((df2[c] > high).sum())
        df2[c] = df2[c].clip(low, high)
        info.append([c, below, above, float(low), float(high)])
    return df2, pd.DataFrame(info, columns=["columna","ajustes_bajo","ajustes_alto","lim_inf","lim_sup"])

def normalize_and_standardize(df: pd.DataFrame):
    df2 = df.copy()
    cols = numeric_cols(df2)
    created = []
    for c in cols:
        x = df2[c].astype(float)
        # Min-Max
        xmin, xmax = x.min(), x.max()
        df2[c + "__minmax"] = 0.0 if xmax == xmin else (x - xmin) / (xmax - xmin)
        created.append(c + "__minmax")
        # Z-score
        std = x.std()
        df2[c + "__zscore"] = 0.0 if std == 0 else (x - x.mean()) / std
        created.append(c + "__zscore")
    return df2, {"cols_creadas": created}

def robust_scale(df: pd.DataFrame):
    df2 = df.copy()
    created = []
    for c in numeric_cols(df2):
        x = df2[c].astype(float)
        med = x.median(); q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = (q3 - q1) if (q3 - q1) != 0 else 1.0
        df2[c + "__robust"] = (x - med) / iqr
        created.append(c + "__robust")
    return df2, {"cols_creadas": created}

def group_and_discretize(df: pd.DataFrame):
    df2 = df.copy()
    created = []
    for c in numeric_cols(df2):
        if df2[c].nunique() > 10:
            try:
                df2[c + "__bin5"] = pd.cut(df2[c], bins=5, include_lowest=True)
                created.append(c + "__bin5")
            except Exception:
                pass
    return df2, {"cols_creadas": created}

def feature_engineering(df: pd.DataFrame):
    df2 = df.copy()
    created = []
    for c in categorical_cols(df2):
        df2[c + "__len"] = df2[c].astype(str).str.len()
        created.append(c + "__len")
    nums = numeric_cols(df2)
    if len(nums) >= 2:
        top2 = nums[:2]
        name = f"{top2[0]}__x__{top2[1]}"
        df2[name] = df2[top2[0]] * df2[top2[1]]
        created.append(name)
    return df2, {"cols_creadas": created}

# =========================
# Excel de evidencias
# =========================
def write_evidences_excel(path: str, evidences: dict):
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for sheet_name, ev in evidences.items():
                if isinstance(ev, pd.DataFrame):
                    ev.to_excel(writer, sheet_name=sheet_name, index=False)
                elif isinstance(ev, dict):
                    pd.DataFrame(list(ev.items()), columns=["clave","valor"]).to_excel(writer, sheet_name=sheet_name, index=False)
                else:
                    pd.DataFrame({"valor": [str(ev)]}).to_excel(writer, sheet_name=sheet_name, index=False)
    except ImportError as e:
        raise ImportError(
            "No se encontró el engine 'openpyxl'. Instala con: pip install openpyxl"
        ) from e

# =========================
# Pipeline principal
# =========================
def run_pipeline(input_path: str, sep: str = ",", outdir: str = "salida"):
    ensure_dir(outdir)

    # 1) Cargar datos (CSV o Excel)
    df = read_input(input_path, sep=sep)

    evidences = {}

    # 2) Técnicas Parte I (orden razonado)
    df, ev = remove_duplicates(df);        evidences["01_duplicados"]   = ev
    df, ev = convert_dtypes(df);           evidences["05_tipos"]        = ev
    df, ev = fix_typos(df);                evidences["08_typos"]        = ev
    df, ev = impute_missing(df);           evidences["02_imputacion"]   = ev
    df, ev = handle_outliers(df);          evidences["03_outliers"]     = ev

    _,  ev = normalize_and_standardize(df); evidences["04_norm_est"]     = ev
    _,  ev = robust_scale(df);              evidences["07_escalado"]     = ev
    _,  ev = group_and_discretize(df);      evidences["09_agrup_disc"]   = ev

    df, ev = feature_engineering(df);      evidences["10_features"]     = ev

    # 3) Codificación categórica (One-Hot)
    cats = categorical_cols(df)
    df_encoded = pd.get_dummies(df, columns=cats, drop_first=False)
    evidences["06_encoding"] = {"columnas_categoricas": cats, "shape_codificado": df_encoded.shape}

    # 4) Guardar resultados
    clean_csv = os.path.join(outdir, "dataset_limpio.csv")
    enc_csv   = os.path.join(outdir, "dataset_codificado.csv")
    xlsx_path = os.path.join(outdir, "evidencias.xlsx")

    df.to_csv(clean_csv, index=False, encoding="utf-8-sig")
    df_encoded.to_csv(enc_csv, index=False, encoding="utf-8-sig")
    write_evidences_excel(xlsx_path, evidences)

    print(f"\n✅ Archivos generados en: {os.path.abspath(outdir)}")
    print(" - dataset_limpio.csv")
    print(" - dataset_codificado.csv")
    print(" - evidencias.xlsx\n")

# =========================
# Entrada (main) con --input opcional
# =========================
def main():
    parser = argparse.ArgumentParser(description="Pipeline simplificado de limpieza y reprocesamiento")
    parser.add_argument("--input", required=False, help="Ruta del archivo de entrada (CSV/XLSX). Por defecto: 'insurance.csv'")
    parser.add_argument("--sep", default=",", help="Separador del CSV (por defecto ',')")
    parser.add_argument("--outdir", default="salida", help="Directorio de salida")
    args = parser.parse_args()

    # Si no se indicó --input, usar 'insurance.csv' por defecto en el CWD
    input_path = args.input if args.input else "insurance.csv"
    if not os.path.isfile(input_path):
        # Mensaje claro si no existe
        raise FileNotFoundError(
            f"No se proporcionó --input y no se encontró '{input_path}' en el directorio actual.\n"
            f"Directorio actual: {os.getcwd()}\n"
            "Soluciones:\n"
            "  - Copia el archivo 'insurance.csv' a esta carpeta, o\n"
            "  - Llama al script con:  --input \"ruta\\a\\tu\\archivo.csv\""
        )

    run_pipeline(input_path=input_path, sep=args.sep, outdir=args.outdir)

if __name__ == "__main__":
    main()
