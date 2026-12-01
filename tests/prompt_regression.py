"""Run the production chatbot against a French regression corpus and save the actual traces."""
import asyncio
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import CLARIFY_MESSAGE, FOLLOWUP_MESSAGE, PERIOD_MESSAGE, SCOPE_MESSAGE, run_agent
import mcp_eco2mix_server as reference


@dataclass
class Case:
    question: str
    expected: str
    tool: str | None = None
    args: dict | None = None
    memory: bool = True
    dashboard: bool = False
    calls: list[tuple[str, dict]] | None = None
    dashboard_params: dict | None = None


def data_case(question, tool, dashboard=False, **args):
    return Case(question, getattr(reference, tool)(**args), tool, args, dashboard=dashboard)


def multi_case(question, calls, dashboard_params=None):
    expected = "\n\n".join(getattr(reference, tool)(**args) for tool, args in calls)
    return Case(question, expected, dashboard=dashboard_params is not None, calls=calls,
                dashboard_params=dashboard_params)


def corpus():
    standalone = []
    add = standalone.append
    dates = [("janvier", 1, 2022), ("mars", 3, 2022), ("août", 8, 2022), ("décembre", 12, 2022),
             ("février", 2, 2023), ("mai", 5, 2023), ("juillet", 7, 2023), ("octobre", 10, 2023),
             ("janvier", 1, 2024), ("avril", 4, 2024), ("juillet", 7, 2024), ("novembre", 11, 2024)]
    demand = ["Quelle est la consommation moyenne en {month} {year} ?",
              "Donne la demande électrique moyenne de {month} {year}.",
              "Consommation électrique, {year}-{number:02d} ?"]
    carbon = ["Quelle était l’intensité carbone en {month} {year} ?",
              "Quel est le taux moyen de CO2 pour {month} {year} ?",
              "Affiche le taux de CO₂ pour {year}-{number:02d}."]
    for i, (month, number, year) in enumerate(dates):
        for phrases, tool in [(demand, "consumption_monthly"), (carbon, "co2_monthly")]:
            add(data_case(phrases[i % 3].format(month=month, year=year, number=number),
                          tool, year=year, months=[number]))

    for year in (2022, 2023, 2024):
        add(data_case(f"Présente le mix électrique de {year}.", "production_mix", year=year))
        for channel in ["Nucléaire", "Hydraulique", "Solaire"]:
            add(data_case(f"Quelle était la part de la filière {channel} en {year} ?",
                          "production_mix", year=year, filiere=channel))
    comparisons = [
        ("Comment a évolué l'intensité carbone entre 2022 et 2024 ?", "2022", "2024", "co2"),
        ("Compare la consommation de janvier 2023 et février 2024.", "2023-01", "2024-02", "consommation"),
        ("Compare la consommation et le taux de CO₂ de janvier et juillet 2024.", "2024-01", "2024-07", "consommation_et_co2"),
        ("Compare le taux de CO₂ entre 2023-02 et 2022-02.", "2023-02", "2022-02", "co2"),
        ("Quelle différence de production entre 2023 et 2024 ?", "2023", "2024", "production"),
        ("Compare la consommation entre 2024-12 et 2024-01.", "2024-12", "2024-01", "consommation"),
        ("Quel est l’écart de consommation entre août et décembre 2022 ?", "2022-08", "2022-12", "consommation"),
        ("Compare la production totale entre 2022 et 2023.", "2022", "2023", "production"),
    ]
    for question, a, b, metric in comparisons:
        add(data_case(question, "compare_periods", period_a=a, period_b=b, metric=metric))
    for year in (2022, 2023, 2024):
        add(data_case(f"Quels sont la MAE, la RMSE et le biais en {year} ?", "forecast_accuracy", period=str(year)))
        add(data_case(f"Compare les pointes de demande en été et en hiver en {year}.", "seasonal_peaks", period=str(year)))
    add(data_case("Les pics de consommation sont-ils différents en été et en hiver ?",
                  "seasonal_peaks", period="2022-2024"))
    add(data_case("Affiche un graphique de la précision des prévisions en mai 2024.",
                  "forecast_accuracy", period="2024-05", dashboard=True))
    add(data_case("Quel est le biais des prévisions en 2023-09 ?", "forecast_accuracy", period="2023-09"))
    add(data_case("MAE et RMSE des prévisions entre 2022 et 2024 ?", "forecast_accuracy", period="2022-2024"))
    add(data_case("Donne les performances des prévisions électriques de 2022.",
                  "forecast_accuracy", period="2022"))
    add(data_case("Affiche le tableau de bord électrique de 2024.",
                  "consumption_monthly", year=2024, dashboard=True))
    add(multi_case("Affiche un graphique de la consommation des trois dernières années",
                   [("consumption_monthly", {"year": year}) for year in (2022, 2023, 2024)],
                   {"periods": ["2022", "2023", "2024"], "view": "consommation"}))
    add(Case("Affiche un graphique du CO₂ sur les 5 dernières années",
             "Le jeu couvre 3 ans, de 2022 à 2024."))
    add(multi_case("Compare en graphique la consommation des deux dernières années",
                   [("compare_periods", {"period_a": "2023", "period_b": "2024", "metric": "consommation"})],
                   {"periods": ["2023", "2024"], "view": "consommation"}))
    add(multi_case("Graphique des pics de consommation en été et en hiver sur les deux dernières années",
                   [("seasonal_peaks", {"period": year}) for year in ("2023", "2024")],
                   {"periods": ["2023", "2024"], "view": "pointes_saisonnières"}))
    add(data_case("Quelle est la consommation moyenne des trois dernières années ?",
                  "consumption_monthly", years=[2022, 2023, 2024]))
    add(multi_case("Quelle était la consommation en janvier des deux dernières années ?",
                   [("consumption_monthly", {"year": year, "months": [1]}) for year in (2023, 2024)]))
    add(multi_case("Graphique du CO₂ en janvier des deux dernières années",
                   [("co2_monthly", {"year": year, "months": [1]}) for year in (2023, 2024)],
                   {"periods": ["2023-01", "2024-01"], "view": "co2"}))
    add(Case("Et laquelle de ces deux années avait le plus de CO₂ ?", FOLLOWUP_MESSAGE))

    for question in [
        "Quelle est la capitale du Japon ?", "Quelle est la consommation électrique en Allemagne ?",
        "Quel est le mix électrique du Portugal en 2024 ?", "Production électrique au Canada en 2022 ?",
        "Quel était le prix de l'électricité en France en 2024 ?", "Quel est le tarif de l'électricité ?",
        "Quelle était la population de Tokyo en 2024 ?", "Quelle météo à Paris en juillet 2024 ?",
        "Donne-moi une recette de crêpes.", "Qui a gagné au football en 2024 ?",
        "Production de la Chine en 2023 ?", "Consommation mondiale en 2024, dans le monde ?",
    ]:
        add(Case(question, SCOPE_MESSAGE))
    for question in [
        "Et en juillet ?", "Et en 2024 ?", "Quelle est la consommation en janvier ?",
        "Quel est le taux de CO₂ ?", "Quel est le mix électrique ?", "Quel était le biais en mai ?",
        "Affiche un graphique.", "Consommation en 2024-13 ?", "Taux de CO₂ en 2024-00 ?",
    ]:
        add(Case(question, CLARIFY_MESSAGE))
    for question in ["Compare la consommation de janvier 2024.",
                     "Et lequel de ces deux mois avait la consommation la plus élevée ?"]:
        add(Case(question, FOLLOWUP_MESSAGE))
    for question in ["Quels étaient les niveaux de CO₂ en 2020 ?", "Quelle consommation en 2025 ?",
                     "Compare le mix de 2022 et 2026.", "Prévisions en 2019 ?", "Et en 2027 ?"]:
        add(Case(question, PERIOD_MESSAGE))

    threads = [
        [data_case("Quelle est la consommation moyenne en janvier 2024 ?", "consumption_monthly", year=2024, months=[1]),
         data_case("Et en juillet ?", "consumption_monthly", year=2024, months=[7]),
         Case("Et en août ?", CLARIFY_MESSAGE, memory=False)],
        [data_case("Quelle est la part du nucléaire en 2022 ?", "production_mix", year=2022, filiere="Nucléaire"),
         data_case("Et en 2024 ?", "production_mix", year=2024, filiere="Nucléaire"),
         data_case("Et en 2023 ?", "production_mix", year=2023, filiere="Nucléaire")],
        [data_case("Quelle part de la filière Solaire en 2023 ?", "production_mix", year=2023, filiere="Solaire"),
         data_case("Et en 2022 ?", "production_mix", year=2022, filiere="Solaire")],
        [data_case("Taux moyen de CO₂ de février 2023 ?", "co2_monthly", year=2023, months=[2]),
         data_case("Et en novembre ?", "co2_monthly", year=2023, months=[11]),
         Case("Et la consommation électrique en Allemagne ?", SCOPE_MESSAGE)],
        [data_case("Compare la consommation de janvier et juillet 2024.", "compare_periods",
                   period_a="2024-01", period_b="2024-07", metric="consommation"),
         data_case("Et lequel de ces deux mois avait la consommation la plus élevée ?", "compare_periods",
                   period_a="2024-01", period_b="2024-07", metric="consommation")],
        [data_case("Compare la consommation de 2022 et 2024.", "compare_periods",
                   period_a="2022", period_b="2024", metric="consommation"),
         data_case("Et laquelle de ces deux années avait le plus de CO₂ ?", "compare_periods",
                   period_a="2022", period_b="2024", metric="co2")],
    ]
    return [[case] for case in standalone] + threads


async def run_corpus(threads=None, concurrency=5):
    # Plusieurs conversations indépendantes, mais les suivis d’un même fil restent séquentiels.
    limit = asyncio.Semaphore(concurrency)
    async def run_thread(index, cases):
        async with limit:
            thread_id = uuid4().hex
            rows = []
            for case in cases:
                answer, steps = await run_agent(case.question, thread_id, use_memory=case.memory)
                calls = case.calls or ([(case.tool, case.args)] if case.tool else [])
                expected_tools = ["describe_dataset", *(tool for tool, _ in calls)] if calls else []
                if case.dashboard:
                    expected_tools.append("make_dashboard")
                correct = ([step["outil"] for step in steps] == expected_tools
                           and (answer.startswith(case.expected + "\n\n") if case.dashboard else answer == case.expected))
                if calls and correct:
                    correct = all(step.get("valide") is True and step["paramètres"] == expected
                                  for step, (_, expected) in zip(steps[1:], calls))
                if case.dashboard and correct:
                    path = Path(__file__).resolve().parents[1] / steps[-1]["sortie"].splitlines()[0]
                    params = steps[-1]["paramètres"]
                    if case.dashboard_params:
                        correct = path.is_file() and params == case.dashboard_params
                    else:
                        period = case.args.get("period") or str(case.args["year"])
                        correct = path.is_file() and params["periods"] == [period]
                rows.append({"fil": index, "question": case.question, "mémoire": case.memory,
                             "attendu": case.expected, "outils_attendus": expected_tools,
                             "paramètres_attendus": [args for _, args in calls] if case.calls else case.args,
                             "dashboard_attendu": case.dashboard_params, "réponse": answer, "trace": steps, "ok": correct})
                if not correct:
                    print(f"ÉCHEC {case.question!r} : {answer[:200]}", flush=True)
            return rows

    threads = corpus() if threads is None else threads
    groups = await asyncio.gather(*(run_thread(i, thread) for i, thread in enumerate(threads, 1)))
    return [row for group in groups for row in group]


def run_and_save(threads=None, filename="prompt_results.json", concurrency=5):
    rows = asyncio.run(run_corpus(threads, concurrency))
    counts = Counter("réussi" if row["ok"] else "échec" for row in rows)
    sources = Counter(row["trace"][1]["source"] for row in rows if len(row["trace"]) > 1 and row["ok"])
    report = Path(__file__).with_name(filename)
    report.write_text(json.dumps({"total": len(rows), "bilan": dict(counts), "sources": dict(sources), "cas": rows},
                                 ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} prompts : {dict(counts)}. Sélection des outils : {dict(sources)}.")
    print(report)
    sys.exit(not all(row["ok"] for row in rows))


if __name__ == "__main__":
    run_and_save()

