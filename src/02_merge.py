import pandas as pd
from config import DATA_DIR, DATA_PROCESSED_DIR, DEPARTEMENT, YEARS


def read_baac_csv(path):
    return pd.read_csv(
        path,
        sep=";",
        low_memory=False,
        dtype={"Num_Acc": str, "Accident_Id": str, "dep": str, "com": str, "id_vehicule": str},
    )


def merge_year(year: int) -> pd.DataFrame:
    print(f"\n--- Traitement année {year} ---")
    caract = read_baac_csv(DATA_DIR / f"caract-{year}.csv")
    lieux = read_baac_csv(DATA_DIR / f"lieux-{year}.csv")
    vehicules = read_baac_csv(DATA_DIR / f"vehicules-{year}.csv")
    usagers = read_baac_csv(DATA_DIR / f"usagers-{year}.csv")

    for df in [caract, lieux, vehicules, usagers]:
        if "Accident_Id" in df.columns:
            df.rename(columns={"Accident_Id": "Num_Acc"}, inplace=True)
        df["Num_Acc"] = df["Num_Acc"].str.strip()

    caract["dep"] = caract["dep"].str.strip().str.zfill(2)
    caract_dep = caract[caract["dep"] == DEPARTEMENT].drop_duplicates(subset=["Num_Acc"])
    print(f"Accidents retenus dans le {DEPARTEMENT} : {len(caract_dep)}")

    lieux_clean = lieux.drop_duplicates(subset=["Num_Acc"])
    vehicules["id_vehicule"] = vehicules["id_vehicule"].str.strip()
    vehicules_clean = vehicules.drop_duplicates(subset=["Num_Acc", "id_vehicule"])

    usagers["id_vehicule"] = usagers["id_vehicule"].str.strip()
    df = usagers.merge(caract_dep, on="Num_Acc", how="inner")
    print(f"Usagers après jointure Caractéristiques : {len(df)}")

    df = df.merge(
        lieux_clean,
        on="Num_Acc",
        how="left",
        validate="many_to_one",
        indicator=True
    )

    print(df["_merge"].value_counts())

    df = df.drop(columns="_merge")
    print(f"Usagers après jointure Lieux : {len(df)}")

    df = df.merge(vehicules_clean, on=["Num_Acc", "id_vehicule"], how="left", suffixes=("", "_veh"))
    print(f"Usagers après jointure Véhicules       : {len(df)}")

    df["annee"] = year
    return df


if __name__ == "__main__":
    dfs = [merge_year(y) for y in YEARS]
    full_df = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal usagers bruts 2023-2025 ({DEPARTEMENT}) : {len(full_df)}")

    n_dup = full_df.duplicated().sum()
    print(f"Doublons exacts détectés : {n_dup}")
    if n_dup > 0:
        full_df = full_df.drop_duplicates()

    full_df["grav"] = pd.to_numeric(full_df["grav"], errors="coerce")
    unknown_mask = ~full_df["grav"].isin([1, 2, 3, 4])
    n_unknown = unknown_mask.sum()
    print(f"Usagers avec gravité inconnue retirés : {n_unknown}")
    full_df = full_df[~unknown_mask].copy()

    full_df["grave"] = full_df["grav"].isin([2, 3]).astype(int)

    n_graves = full_df["grave"].sum()
    print(f"Total usagers retenus : {len(full_df)}")
    print(f"Total cas graves (tués + hospitalisés) : {n_graves} ({full_df['grave'].mean():.2%})")
    assert n_graves >= 500, f"Contrainte non respectée : seulement {n_graves} cas graves (< 500) !"

    summary = full_df.groupby("annee")["grave"].agg(effectif="count", cas_graves="sum", taux_grave="mean")
    print("\nRépartition par année :\n", summary)

    out_path = DATA_PROCESSED_DIR / "baac_78_merged.parquet"
    full_df.to_parquet(out_path, index=False)
    print(f"\nFichier sauvegardé : {out_path}")
