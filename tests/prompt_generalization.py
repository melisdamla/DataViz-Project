"""Prompts distincts du corpus initial, avec d’autres formulations et périodes."""
import sys

from prompt_regression import Case, data_case, run_and_save
from agent import CLARIFY_MESSAGE, FOLLOWUP_MESSAGE, SCOPE_MESSAGE

cases = [
    data_case("En France, quelle a été la demande en électricité en mars 2024 ?",
              "consumption_monthly", year=2024, months=[3]),
    data_case("Combien d'électricité a-t-on consommé en moyenne en septembre 2023 ?",
              "consumption_monthly", year=2023, months=[9]),
    data_case("Le taux de CO₂ a-t-il diminué de 2023 à 2024 ?",
              "compare_periods", period_a="2023", period_b="2024", metric="co2"),
    data_case("Quelle baisse de l'intensité carbone entre août 2022 et octobre 2023 ?",
              "compare_periods", period_a="2022-08", period_b="2023-10", metric="co2"),
    data_case("L'hiver ou l'été : à quelle saison la demande électrique atteint-elle son maximum ?",
              "seasonal_peaks", period="2022-2024"),
    data_case("Quelle proportion de la production vient des éoliennes en 2024 ?",
              "production_mix", year=2024, filiere="Éolien"),
    data_case("Quel poids a l'hydroélectricité dans le mix de 2023 ?",
              "production_mix", year=2023, filiere="Hydraulique"),
    data_case("Donne les performances des prévisions de consommation pour novembre 2022.",
              "forecast_accuracy", period="2022-11"),
    data_case("Quels résultats ont donné les prévisions en 2023 ?", "forecast_accuracy", period="2023"),
    data_case("Je veux voir le tableau de bord électrique de 2023.",
              "consumption_monthly", year=2023, dashboard=True),
    data_case("Donne le bilan des filières de production en 2022.", "production_mix", year=2022),
    Case("Et pour août ?", CLARIFY_MESSAGE),
    Case("Compare les émissions de mars 2024.", FOLLOWUP_MESSAGE),
    Case("Je veux la demande de Strasbourg en septembre 2024.", SCOPE_MESSAGE),
    Case("D'où vient l'électricité en Autriche en 2024 ?", SCOPE_MESSAGE),
    Case("Quelle est la capitale de la Norvège ?", SCOPE_MESSAGE),
]
threads = [
    [data_case("Donne la consommation moyenne de février 2023.", "consumption_monthly", year=2023, months=[2]),
     data_case("Et pour octobre ?", "consumption_monthly", year=2023, months=[10]),
     data_case("Et en 2022 ?", "consumption_monthly", year=2022, months=[10])],
    [data_case("Quelle part du mix revient au charbon en 2024 ?", "production_mix", year=2024, filiere="Charbon"),
     data_case("Pour 2022 ?", "production_mix", year=2022, filiere="Charbon")],
    [data_case("Quel était le taux de CO₂ en décembre 2022 ?", "co2_monthly", year=2022, months=[12]),
     data_case("Et pour avril 2023 ?", "co2_monthly", year=2023, months=[4]),
     Case("Et pour mai ?", CLARIFY_MESSAGE, memory=False)],
]

fresh = [
    data_case("En moyenne, combien les Français ont-ils consommé en juin 2022 ?",
              "consumption_monthly", year=2022, months=[6]),
    data_case("L’intensité carbone a-t-elle augmenté de novembre 2023 à février 2024 ?",
              "compare_periods", period_a="2023-11", period_b="2024-02", metric="co2"),
    data_case("Quelle fraction du mix le photovoltaïque représente-t-il en 2023 ?",
              "production_mix", year=2023, filiere="Solaire"),
    data_case("Comment juger la qualité des prévisions électriques en avril 2024 ?",
              "forecast_accuracy", period="2024-04"),
    data_case("À quel niveau se situe la qualité des prévisions en 2022 ?",
              "forecast_accuracy", period="2022"),
    data_case("Quelle est la plus forte pointe de demande, été ou hiver en 2023 ?",
              "seasonal_peaks", period="2023"),
    Case("Quelle était la consommation à Bordeaux en juin 2024 ?", SCOPE_MESSAGE),
    Case("Quelle était la demande d’électricité en hiver ?", CLARIFY_MESSAGE),
]

if __name__ == "__main__":
    if "--fresh" in sys.argv:
        run_and_save([[case] for case in fresh], "generalization_fresh.json", concurrency=2)
    else:
        run_and_save([[case] for case in cases] + threads, "generalization_results.json", concurrency=2)
