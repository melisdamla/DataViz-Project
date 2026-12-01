"""Données et calculs partagés par le notebook, MCP et Plotly."""
from functools import lru_cache
from math import isfinite
from pathlib import Path
import re

import pandas as pd
# Chargement, nettoyage, agrégation et calcul des indicateurs métier.

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "eco2mix-national-cons-def.csv"
YEARS = (2022, 2023, 2024)
FILIÈRES = {
    "Nucléaire (MW)": "Nucléaire", "Hydraulique (MW)": "Hydraulique",
    "Eolien (MW)": "Éolien", "Solaire (MW)": "Solaire",
    "Gaz (MW)": "Gaz", "Charbon (MW)": "Charbon",
    "Fioul (MW)": "Fioul", "Bioénergies (MW)": "Bioénergies",
}
MESURES = {
    "Consommation (MW)": "consommation_mw",
    "Taux de CO2 (g/kWh)": "co2_g_kwh",
    **FILIÈRES,
}
PRÉVISIONS = {"Prévision J-1 (MW)": "prévision_j1_mw", "Prévision J (MW)": "prévision_j_mw"}
INDICATEURS = {"consommation": "GW", "co2": "gCO₂/kWh", "production": "TWh"}


def select_observations(raw):
    """Sélectionne le statut et la période, et convertit l’horodatage."""
    selected = raw["Périmètre"].eq("France") & raw["Nature"].eq("Données définitives")
    columns = {**MESURES, **PRÉVISIONS, "Date et Heure": "utc"}
    data = raw.loc[selected, ["Date", "Heure", *columns]].rename(columns=columns).copy()
    data["utc"] = pd.to_datetime(data["utc"], utc=True, errors="raise")
    if data["utc"].isna().any():
        raise ValueError("Horodatage définitif manquant.")
    # Les mois et les années sont déterminés dans le fuseau horaire français.
    data["local"] = data["utc"].dt.tz_convert("Europe/Paris")
    data["année"] = data["local"].dt.year
    data = data.loc[data["année"].isin(YEARS)].copy()
    for column in [*MESURES.values(), *PRÉVISIONS.values()]:
        data[column] = pd.to_numeric(data[column], errors="raise")
        if data[column].isin([float("inf"), float("-inf")]).any():
            raise ValueError(f"Valeur non finie dans {column}.")
    return data


def resolve_clock_changes(data):
    """Garde le libellé local cohérent et expose les paires pour l’audit."""
    coherent = (data["Date"] + " " + data["Heure"]).eq(data["local"].dt.strftime("%Y-%m-%d %H:%M"))
    collisions = data.loc[data.duplicated("utc", keep=False)].copy()
    collisions["libellé_cohérent"] = coherent.loc[collisions.index]
    for _, group in collisions.groupby("utc"):
        if len(group) != 2 or group["libellé_cohérent"].sum() != 1:
            raise ValueError("Libellés contradictoires au même instant UTC.")
        if len(group[list(MESURES.values())].drop_duplicates()) != 1:
            raise ValueError("Mesures contradictoires au même instant UTC.")
    if not data.loc[~coherent, "utc"].isin(collisions["utc"]).all():
        raise ValueError("Une mesure isolée porte un libellé local incohérent.")
    return data.loc[coherent].sort_values("utc").copy(), collisions.sort_values(["utc", "Heure"])


def half_hours(data):
    """Sélectionne les observations réalisées et prépare les clés d’agrégation."""
    frame = data.loc[data["local"].dt.minute.isin([0, 30])].copy()
    frame["mois"] = frame["local"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    frame["mix_complet"] = frame[list(FILIÈRES.values())].notna().all(axis=1)
    return frame


# Le cache évite de relire et nettoyer le CSV à chaque appel dans le même processus.
@lru_cache(maxsize=1)
def load_data():
    columns = ["Périmètre", "Nature", "Date", "Heure", "Date et Heure", *MESURES, *PRÉVISIONS]
    raw = pd.read_csv(CSV_PATH, sep=";", encoding="utf-8-sig", usecols=columns, low_memory=False)
    data, _ = resolve_clock_changes(select_observations(raw))
    return half_hours(data)


def period_data(period, frame=None):
    """Retourne une année YYYY ou un mois YYYY-MM."""
    if not re.fullmatch(r"\d{4}(?:-(?:0[1-9]|1[0-2]))?", str(period)):
        raise ValueError("Format de période attendu : AAAA ou AAAA-MM.")
    year = int(str(period)[:4])
    if year not in YEARS:
        raise ValueError("Période indisponible. Choisir une année entre 2022 et 2024.")
    data = load_data() if frame is None else frame
    result = data.loc[data["année"].eq(year)]
    if len(str(period)) == 7:
        result = result.loc[result["mois"].dt.month.eq(int(str(period)[5:]))]
    if result.empty:
        raise ValueError(f"Aucune observation pour {period}.")
    return result


def monthly_values(data):
    result = data.groupby("mois")[["consommation_mw", "co2_g_kwh"]].mean()
    result["consommation_gw"] = result["consommation_mw"] / 1000
    return result


def monthly(year, measure):
    return monthly_values(period_data(str(year)))[measure].dropna()


def production_values(data):
    complete = data.loc[data["mix_complet"], list(FILIÈRES.values())]
    if complete.empty:
        raise ValueError("Aucun créneau avec les huit filières renseignées.")
    values = complete.sum().mul(0.5 / 1_000_000).sort_values(ascending=False)
    if not all(map(isfinite, values)) or not isfinite(values.sum()) or values.sum() <= 0:
        raise ValueError("Le total de production est invalide.")
    return values


def production(year):
    return production_values(period_data(str(year)))


def seasonal_demand(data):
    """Séries demi-horaires observées en hiver et en été calendaires."""
    return {
        season: data.loc[data["mois"].dt.month.isin(months)].dropna(subset=["consommation_mw"])
        for season, months in (("Hiver", [12, 1, 2]), ("Été", [6, 7, 8]))
    }


def forecast_scores(data):
    actual = "consommation_mw"
    # Les horizons J-1 et J sont comparés sur les mêmes demi-heures disponibles.
    sample = data.dropna(subset=[actual, *PRÉVISIONS.values()])
    if sample.empty:
        raise ValueError("Aucune demi-heure commune aux deux prévisions et à la mesure.")
    rows = []
    for horizon, column in zip(("J-1", "J"), PRÉVISIONS.values()):
        error = sample[column] - sample[actual]
        mae = error.abs().mean()
        rmse = (error.pow(2).mean()) ** 0.5
        # Comme l'erreur vaut prévision moins réalisé, un biais négatif indique une sous-estimation.
        bias = error.mean()
        if not all(map(isfinite, (mae, rmse, bias))):
            raise ValueError("Un score de prévision n’est pas fini.")
        rows.append({"Horizon": horizon, "Créneaux": len(sample),
                     "MAE (MW)": mae, "RMSE (MW)": rmse, "Biais (MW)": bias})
    return pd.DataFrame(rows)


def indicator(data, metric):
    if metric == "production":
        return production_values(data).sum()
    column = {"consommation": "consommation_mw", "co2": "co2_g_kwh"}[metric]
    values = data[column].dropna()
    if values.empty:
        raise ValueError(f"Aucune mesure renseignée pour {metric}.")
    value = values.mean() / (1000 if metric == "consommation" else 1)
    if not isfinite(value):
        raise ValueError(f"Résultat non fini pour {metric}.")
    return value
