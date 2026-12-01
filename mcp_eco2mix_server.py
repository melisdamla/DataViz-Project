"""Expose the analysis functions over MCP, using standard input/output."""
# Exposition des fonctions d'analyse via le protocole MCP.
from typing import Literal

from mcp.server.fastmcp import FastMCP

from eco2mix_data import (
    FILIÈRES, INDICATEURS, YEARS, forecast_scores, indicator, load_data, monthly, period_data,
    production_values, seasonal_demand,
)
# Initialise le serveur MCP chargé d'exposer les outils d'analyse métier.
# Le serveur est exécuté dans un processus Python distinct de l'application.
# MCP permet au client de découvrir et d'appeler les outils
# sans connaître leur implémentation interne.

mcp = FastMCP("ÉCO₂mix France")

# Le décorateur @mcp.tool() enregistre une fonction Python
# comme outil accessible via le protocole MCP.
# Les annotations de types définissent le schéma des paramètres.
# Les docstrings décrivent les capacités des outils au client et au LLM.


# Outil de contextualisation qui retourne les métadonnées du dataset :
# source, périmètre géographique, période, indicateurs et couverture.
# Il est appelé automatiquement par Python au début de l'analyse.
# Sa sortie complète le system prompt lorsque le chemin ReAct est utilisé.
@mcp.tool()
def describe_dataset() -> str:
    """Décrit le périmètre temporel, les mesures disponibles et la couverture."""
    try:
        counts = load_data().groupby("année").size()
        coverage = ", ".join(f"{year}: {count} demi-heures" for year, count in counts.items())
        return (
            "France, RTE éCO₂mix, données définitives 2022–2024. "
            "Consommation (MW), taux de CO₂ (gCO₂/kWh) et huit filières de production. "
            f"Créneaux observés : {coverage}. Deux demi-heures d’automne absentes par an."
        )
    except (OSError, ValueError) as error:
        return f"Erreur de lecture des données : {error}"


# Fonction interne partagée par consumption_monthly et co2_monthly.
# Récupère les moyennes mensuelles d'un indicateur pour une année donnée,
# puis applique un filtre sur les mois si nécessaire.
# Cette fonction n'est pas exposée comme outil MCP.
def selected_months(year, measure, months):
    values = monthly(year, measure)
    if months is not None:
        if not months or any(type(month) is not int or month not in range(1, 13) for month in months):
            raise ValueError("Les mois doivent être compris entre 1 et 12.")
        values = values[values.index.month.isin(months)]
        if set(months) != set(values.index.month):
            raise ValueError("Un mois demandé est absent des mesures disponibles.")
    if values.empty:
        raise ValueError("Aucune mesure renseignée.")
    return values


# Outil d'analyse de la consommation électrique moyenne en GW.
# Deux modes d'utilisation sont possibles :
# - year et months : moyennes mensuelles pour une année donnée.
# - years : moyenne globale des observations sur plusieurs années.
# Le DataFrame reste côté Python ; seul le résultat textuel est transmis
# à l'application cliente via MCP.
#
# Exemples de paramètres :
# {"year": 2024, "months": [1, 7]}
# {"years": [2022, 2023, 2024]}
@mcp.tool()
def consumption_monthly(year: int | None = None, months: list[int] | None = None,
                        years: list[int] | None = None) -> str:
    """Retourne les moyennes mensuelles en GW pour year, avec months facultatif.

    Fournir years à la place pour la moyenne globale des demi-heures sur ces années.
    """
    try:
        if years is not None:
            if year is not None or months is not None or not years or not set(years).issubset(YEARS):
                raise ValueError("Indiquer uniquement des années couvertes pour une moyenne globale.")
            data = load_data()
            selected = data.loc[data["année"].isin(years)]
            if not set(years).issubset(selected["année"].unique()):
                raise ValueError("Une année demandée est absente des mesures.")
            label = ", ".join(map(str, sorted(set(years))))
            return f"Consommation moyenne, {label} (GW)\nEnsemble: {indicator(selected, 'consommation'):.2f}"
        if year is None:
            raise ValueError("Indiquer une année.")
        values = selected_months(year, "consommation_gw", months)
        return f"Consommation moyenne, {year} (GW)\n" + "\n".join(
            f"{month:%Y-%m}: {value:.2f}" for month, value in values.items()
        )
    except (OSError, ValueError) as error:
        return f"Consommation indisponible : {error}"

# Calcule la production énergétique en TWh et la part de chaque filière.
# Les résultats peuvent porter sur une année entière ou un mois précis.
# Le paramètre filiere permet de limiter l'affichage à une seule filière.
#
# Exemples :
# {"year": 2024}
# {"year": 2024, "filiere": "Nucléaire"}
# {"year": 2024, "month": 5, "filiere": "Solaire"}
@mcp.tool()
def production_mix(year: int, filiere: str | None = None, month: int | None = None) -> str:
    """Retourne les TWh et parts du mix. filiere peut limiter le résultat à une filière du jeu."""
    try:
        if filiere is not None and filiere not in FILIÈRES.values():
            raise ValueError("Filière inconnue.")
        period = str(year) if month is None else f"{year}-{month:02d}"
        values = production_values(period_data(period))
        total = values.sum()
        if filiere is not None:
            values = values.loc[[filiere]]
        return f"Production sur les demi-heures communes, {period}\n" + "\n".join(
            f"{filière}: {value:.2f} TWh ({100 * value / total:.2f} %)"
            for filière, value in values.items()
        )
    except (OSError, ValueError) as error:
        return f"Mix de production indisponible : {error}"

# Calcule la moyenne temporelle mensuelle du taux de CO2 fourni par RTE.
# L'unité utilisée est le gramme de CO2 par kilowattheure (gCO2/kWh).
# Une année entière ou une liste de mois peut être sélectionnée.
#
# Exemple : {"year": 2024, "months": [1, 7]}.
@mcp.tool()
def co2_monthly(year: int, months: list[int] | None = None) -> str:
    """Retourne la moyenne temporelle mensuelle du taux RTE en gCO₂/kWh pour une année 2022–2024. Si months est renseigné, limite aux mois numérotés de 1 à 12."""
    try:
        values = selected_months(year, "co2_g_kwh", months)
        return f"Taux moyen par demi-heure, {year} (gCO₂/kWh)\n" + "\n".join(
            f"{month:%Y-%m}: {value:.2f}" for month, value in values.items()
        )
    except (OSError, ValueError) as error:
        return f"Taux de CO₂ indisponible : {error}"

# Évalue la précision des prévisions de consommation électrique
# aux horizons J-1 (veille) et J (jour même).
#
# Trois métriques sont calculées :
# - MAE : moyenne des erreurs absolues.
# - RMSE : racine carrée de la moyenne des erreurs au carré.
# - Biais : moyenne des erreurs signées.
#
# L'erreur est définie par : prévision - consommation réalisée.
# Un biais négatif indique une sous-estimation moyenne.
# Un biais positif indique une surestimation moyenne.
#
# Le paramètre period accepte une année, un mois précis
# ou l'ensemble de la période 2022-2024.
@mcp.tool()
def forecast_accuracy(period: str) -> str:
    """Calcule MAE, RMSE et biais des prévisions J-1 et J. period : AAAA, AAAA-MM ou 2022-2024."""
    try:
        data = load_data() if period == "2022-2024" else period_data(period)
        scores = forecast_scores(data)
        return (f"Prévisions {period} · erreur = prévision − réalisé · MW\n"
                + scores.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    except (OSError, ValueError) as error:
        return f"Prévisions indisponibles : {error}"


# Compare les pointes de consommation électrique observées
# en hiver et en été.
# Une pointe correspond à la consommation maximale enregistrée
# sur une demi-heure, et non à une consommation moyenne.
@mcp.tool()
def seasonal_peaks(period: str) -> str:
    """Compare les pointes de consommation en été et en hiver pour AAAA ou 2022-2024."""
    try:
        data = load_data() if period == "2022-2024" else period_data(period)
        peaks = {}
        lines = [f"Pointes saisonnières · {period} · maximum sur une demi-heure (GW)"]
        for season, measures in seasonal_demand(data).items():
            if measures.empty:
                raise ValueError(f"Aucune mesure pour la saison {season}.")
            peak = measures.loc[measures["consommation_mw"].idxmax()]
            peaks[season] = peak["consommation_mw"] / 1000
            lines.append(f"{season} : {peaks[season]:.2f} GW le {peak['local']:%d/%m/%Y à %H:%M} (heure locale).")
        lines.append(f"Écart hiver moins été : {peaks['Hiver'] - peaks['Été']:+.2f} GW.")
        return "\n".join(lines)
    except (OSError, ValueError) as error:
        return f"Comparaison saisonnière indisponible : {error}"

# Outil générique permettant de comparer deux années ou deux mois
# selon un ou plusieurs indicateurs métier.
@mcp.tool()
def compare_periods(
    period_a: str, period_b: str,
    metric: Literal["consommation", "co2", "production", "consommation_et_co2"],
) -> str:
    """Compare deux périodes AAAA ou AAAA-MM. Calcule les deux valeurs, l’écart B − A et le maximum."""
    try:
        if period_a == period_b:
            raise ValueError("Choisir deux périodes distinctes.")
        if metric not in {*INDICATEURS, "consommation_et_co2"}:
            raise ValueError("Indicateur inconnu.")
        first, second = period_data(period_a), period_data(period_b)
        metrics = ("consommation", "co2") if metric == "consommation_et_co2" else (metric,)
        lines = []
        for name in metrics:
            a, b = indicator(first, name), indicator(second, name)
            unit = INDICATEURS[name]
            # Comparer à la précision affichée, comme lors de la lecture du tableau.
            a, b = round(a, 2), round(b, 2)
            highest = "égalité" if a == b else (period_a if a > b else period_b)
            lines.append(
                f"{name} : {period_a} = {a:.2f} {unit} ; {period_b} = {b:.2f} {unit}. "
                f"Écart (B − A) : {b - a:+.2f} {unit}. Maximum : {highest}."
            )
        return "\n".join(lines)
    except (OSError, ValueError) as error:
        return f"Comparaison indisponible : {error}"

# Démarre le serveur uniquement lorsque ce fichier est exécuté directement.
# Un simple import du module ne déclenche pas le serveur.
if __name__ == "__main__":
    # Lance le serveur MCP avec le transport standard input/output.
    # Le client MCP communique avec le serveur via les flux du processus :
    # - stdin : réception des requêtes du client.
    # - stdout : transmission des réponses au client.
    #
    # Les échanges utilisent le protocole MCP, fondé sur JSON-RPC.
    # Le serveur reçoit le nom de l'outil et ses paramètres,
    # exécute la fonction Python correspondante et retourne son résultat.
    # Aucun serveur HTTP distant n'est nécessaire dans cette architecture.
    #
    # Le serveur MCP ne contient pas de LLM.
    # Il expose des fonctions métier prédéfinies dont les calculs
    # sont déterministes et indépendants de l'agent ReAct.
    mcp.run(transport="stdio")

