"""Tableaux de bord Plotly adaptés à l’indicateur demandé."""
import re
from typing import Literal
from uuid import uuid4
# Construction des graphiques Plotly et génération des fichiers HTML.
# Réutilise les fonctions métier de eco2mix_data.py pour éviter
# de maintenir deux implémentations différentes des mêmes calculs.

import plotly.graph_objects as go
from langchain_core.tools import tool
from plotly.subplots import make_subplots

from eco2mix_data import (
    ROOT, forecast_scores, indicator, load_data, monthly_values, period_data,
    production_values, seasonal_demand,
)

# Répertoire local dans lequel les dashboards HTML sont enregistrés.
# Les fichiers générés seront ensuite intégrés dans l'interface Streamlit.
ASSETS = ROOT / "assets"

# Définit les types de dashboards disponibles avec Literal.
# Chaque vue correspond à un ensemble de deux graphiques adaptés
# aux indicateurs demandés par l'utilisateur.
# Cette annotation contribue également au schéma du tool LangChain.
DashboardView = Literal["ensemble", "consommation", "co2", "production", "prévisions",
                        "consommation_et_co2", "co2_et_production", "pointes_saisonnières"]


# Extrait le chemin du fichier HTML retourné par make_dashboard.
# Seuls les chemins respectant le format attendu sont acceptés.
def dashboard_path(output: str):
    """Identifie uniquement le fichier produit par le tool local."""
    first_line = output.partition("\n")[0]
    if re.fullmatch(r"assets/dashboard-[a-f0-9]{32}\.html", first_line):
        return ASSETS / first_line.removeprefix("assets/")
    return None

# Fonction principale de construction des dashboards interactifs.
# Reçoit les périodes, le type de vue et éventuellement une filière.
# Utilise les fonctions métier partagées dans eco2mix_data.py
# pour conserver une logique de calcul commune avec les outils MCP.
# Retourne une figure Plotly sans l'enregistrer immédiatement sur disque.
def dashboard_figure(periods: list[str], view: DashboardView = "ensemble", filiere: str | None = None):
    if not periods:
        raise ValueError("Indiquer au moins une période.")
    panels = {
        "ensemble": ("Consommation moyenne", "Production par filière"),
        "consommation": ("Consommation moyenne (GW)", "Pointe par intervalle (GW)"),
        "co2": ("Taux moyen (gCO₂/kWh)", "Maximum sur une demi-heure (gCO₂/kWh)"),
        "production": ("Production par filière (TWh)", "Part du mix (%)"),
        "prévisions": ("MAE et RMSE (MW)", "Biais moyen (MW)"),
        "consommation_et_co2": ("Consommation moyenne (GW)", "Taux moyen (gCO₂/kWh)"),
        "co2_et_production": ("Taux moyen (gCO₂/kWh)", "Production par filière (TWh)"),
        "pointes_saisonnières": ("Pointe observée par saison (GW)", "Consommation moyenne par heure locale (GW)"),
    }
    if view not in panels:
        raise ValueError("Vue inconnue.")
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.20, subplot_titles=panels[view])
    kpis = []
    for period in dict.fromkeys(periods):
        data = load_data() if period == "2022-2024" and view == "pointes_saisonnières" else period_data(period)
        if view == "pointes_saisonnières":
            seasons = seasonal_demand(data)
            peaks = {}
            for name, observations in seasons.items():
                if observations.empty:
                    raise ValueError(f"Aucune mesure en {name.lower()}.")
                peaks[name] = observations["consommation_mw"].max() / 1000
                hourly = observations.groupby(observations["local"].dt.hour)["consommation_mw"].mean() / 1000
                fig.add_trace(go.Scatter(x=hourly.index, y=hourly, name=f"{period} · {name}",
                                         mode="lines+markers"), row=2, col=1)
            fig.add_trace(go.Bar(x=list(peaks), y=list(peaks.values()), name=period), row=1, col=1)
            fig.update_xaxes(title_text="Heure locale", row=2, col=1)
            kpis.append(f"{period} · pointe hivernale {peaks['Hiver']:.1f} GW")
            continue
        # Une vue mensuelle montre les jours. Une vue annuelle montre les mois.
        if len(period) == 7:
            dates = data["local"].dt.tz_localize(None).dt.normalize()
            timeline = data.groupby(dates)[["consommation_mw", "co2_g_kwh"]].mean()
            timeline["consommation_gw"] = timeline["consommation_mw"] / 1000
        else:
            dates = data["mois"]
            timeline = monthly_values(data)

        if view == "prévisions":
            scores = forecast_scores(data).set_index("Horizon")
            for metric in ("MAE", "RMSE"):
                fig.add_trace(go.Bar(x=scores.index, y=scores[f"{metric} (MW)"],
                                     name=f"{period} · {metric}"), row=1, col=1)
            fig.add_trace(go.Bar(x=scores.index, y=scores["Biais (MW)"],
                                 name=period, showlegend=False), row=2, col=1)
            kpis.append(f"{period} · MAE à J {scores.at['J', 'MAE (MW)']:.1f} MW")
            continue

        if view in {"ensemble", "production", "co2_et_production"}:
            mix = production_values(data)
            total = mix.sum()
            if view in {"production", "co2_et_production"} and filiere:
                if filiere not in mix.index:
                    raise ValueError("Filière indisponible.")
                mix = mix.loc[[filiere]]
            row = 1 if view == "production" else 2
            fig.add_trace(go.Bar(x=mix.index, y=mix, name=f"{period} · TWh"), row=row, col=1)
            if view == "production":
                fig.add_trace(go.Bar(x=mix.index, y=100 * mix / total, name=f"{period} · %"),
                              row=2, col=1)
                kpis.append(f"{period} · {filiere} : {mix.iloc[0]:.1f} TWh" if filiere
                            else f"{period} · {total:.1f} TWh · {mix.index[0]} en tête")
                continue

        column = "co2_g_kwh" if view in {"co2", "co2_et_production"} else "consommation_gw"
        fig.add_trace(go.Scatter(x=timeline.index, y=timeline[column], mode="lines+markers",
                                 name=period), row=1, col=1)
        if view == "consommation":
            peaks = data.groupby(dates)["consommation_mw"].max() / 1000
            fig.add_trace(go.Scatter(x=peaks.index, y=peaks, mode="lines+markers",
                                     name=f"{period} · pointe"), row=2, col=1)
        if view == "consommation_et_co2":
            fig.add_trace(go.Scatter(x=timeline.index, y=timeline["co2_g_kwh"], mode="lines+markers",
                                     name=f"{period} · CO₂"), row=2, col=1)
        if view == "co2":
            peaks = data.groupby(dates)["co2_g_kwh"].max()
            fig.add_trace(go.Scatter(x=peaks.index, y=peaks, mode="lines+markers",
                                     name=f"{period} · maximum"), row=2, col=1)
        if view in {"co2", "consommation_et_co2", "co2_et_production"}:
            co2 = indicator(data, "co2")
            kpis.append(f"{period} · {co2:.1f} gCO₂/kWh")
        else:
            demand = indicator(data, "consommation")
            kpis.append(f"{period} · demande moyenne {demand:.1f} GW")

    fig.update_layout(title="ÉCO₂mix · France<br><sup>" + " | ".join(kpis) + "</sup>",
                      barmode="group", height=650, template="plotly_white")
    return fig


# Outil local chargé de générer un dashboard HTML interactif
# à partir des paramètres préparés par agent.py.
#
# La génération graphique appartient à la couche de présentation.
# L'outil dispose directement de Plotly, des fonctions métier partagées
# et du système de fichiers local.
# Aucun échange supplémentaire entre le client et le serveur MCP
# n'est donc nécessaire pour générer le dashboard.
#
# Le LLM ne génère ni le code Plotly ni les valeurs affichées.
# L'agent appelle une fonction de visualisation prédéfinie.

# Exemple de paramètres :
# {
#     "periods": ["2024-01", "2024-07"],
#     "view": "consommation"
# }
#
# Exemple avec une filière :
# {
#     "periods": ["2022", "2024"],
#     "view": "production",
#     "filiere": "Nucléaire"
# }

@tool
def make_dashboard(periods: list[str], view: DashboardView = "ensemble", filiere: str | None = None) -> str:
    """Génère deux graphiques et des KPI à partir des périodes, de la vue et de la filière validées."""
    try:
        ASSETS.mkdir(exist_ok=True)
        path = ASSETS / f"dashboard-{uuid4().hex}.html"
        # Le fichier embarque Plotly pour afficher les graphiques sans ressource externe.
        dashboard_figure(periods, view, filiere).write_html(path, include_plotlyjs=True)
        return f"assets/{path.name}\nTableau de bord {view} · {', '.join(periods)}."
    except (OSError, ValueError) as error:
        return f"Dashboard indisponible : {error}"


# Permet d'exécuter ce module indépendamment de Streamlit,
# de LangGraph, du LLM et du serveur MCP.
# Utile pour tester directement la génération des visualisations.
if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    dashboard_figure(["2024"]).write_html(ASSETS / "dashboard.html", include_plotlyjs=True)
