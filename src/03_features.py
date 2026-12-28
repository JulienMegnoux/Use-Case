import json
import pandas as pd
import numpy as np
from config import DATA_DIR, DATA_PROCESSED_DIR


def build_commune_density() -> pd.DataFrame:
    with open(DATA_DIR / "communes_78.json", "r", encoding="utf-8") as f:
        communes = json.load(f)
    df_surf = pd.DataFrame(communes)[["code", "surface"]]
    df_surf["superficie_km2"] = df_surf["surface"] / 100.0

    ban = pd.read_csv(DATA_DIR / "ban_78.csv.gz", sep=";", usecols=["code_insee"], dtype={"code_insee": str})
    ban_counts = ban["code_insee"].str.strip().value_counts().reset_index()
    ban_counts.columns = ["code", "nb_adresses"]

    df_dens = df_surf.merge(ban_counts, on="code", how="left")
    df_dens["nb_adresses"] = df_dens["nb_adresses"].fillna(0)
    df_dens["densite_adresses_km2"] = df_dens["nb_adresses"] / df_dens["superficie_km2"]
    return df_dens[["code", "densite_adresses_km2"]]


def engineer_features():
    df = pd.read_parquet(DATA_PROCESSED_DIR / "baac_78_merged.parquet")
    df.replace([-1, "-1", " -1", "N/A", ""], np.nan, inplace=True)

    df["an_nais"] = pd.to_numeric(df["an_nais"], errors="coerce")
    df["age"] = df["annee"] - df["an_nais"]
    df.loc[(df["age"] < 0) | (df["age"] > 110), "age"] = np.nan

    df["heure"] = pd.to_numeric(df["hrmn"].astype(str).str.split(":").str[0], errors="coerce")
    df["nuit"] = np.where(
        df["heure"].isna(),
        np.nan,
        df["heure"].isin(
            [22, 23, 0, 1, 2, 3, 4, 5]
        ).astype(float)
    )

    df["com"] = df["com"].astype(str).str.strip().str.zfill(5)
    df_dens = build_commune_density()
    df = df.merge(df_dens, left_on="com", right_on="code", how="left")

    n_unmatched = df["densite_adresses_km2"].isna().sum()
    print(f"Lignes sans correspondance commune (densité BAN/Geo) : {n_unmatched} / {len(df)}")

    cat_cols = [
        "lum", "agg", "int", "atm", "col",
        "catr", "circ", "prof", "plan", "surf",
        "catv", "obs", "obsm", "choc", "manv",
        "place", "catu", "sexe", "trajet", "secu1",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).replace("nan", "Inconnu")

    num_features = ["age", "heure", "nuit", "nbv", "vma", "densite_adresses_km2"]
    for col in ["nbv", "vma"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    selected_cols = (
        ["Num_Acc", "annee", "grave"]
        + [c for c in num_features if c in df.columns]
        + [c for c in cat_cols if c in df.columns]
    )
    df_clean = df[selected_cols].copy()

    out_path = DATA_PROCESSED_DIR / "baac_78_features.parquet"
    df_clean.to_parquet(out_path, index=False)
    print(f"Dataset modélisation prêt ({df_clean.shape[0]} lignes, {df_clean.shape[1]} colonnes) -> {out_path}")


if __name__ == "__main__":
    engineer_features()
