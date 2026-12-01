"""Tests reproductibles sans Ollama (les essais réels figurent dans le notebook)."""
import unittest
from unittest.mock import AsyncMock, patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pandas as pd
from streamlit.testing.v1 import AppTest

from agent import (
    CLARIFY_MESSAGE, FOLLOWUP_MESSAGE, PERIOD_MESSAGE, RESULT_MESSAGE, SCOPE_MESSAGE,
    explicit_call, guard_input, run_agent, verified_steps,
)
from eco2mix_data import ROOT, forecast_scores
from mcp_eco2mix_server import compare_periods, consumption_monthly, forecast_accuracy
from mcp_eco2mix_server import production_mix, seasonal_peaks


class GuardrailTests(unittest.IsolatedAsyncioTestCase):
    async def test_routes_stop_before_mcp(self):
        cases = [
            ("Quelle est la population de Tokyo ?", SCOPE_MESSAGE),
            ("Quel est le taux de CO₂ ?", CLARIFY_MESSAGE),
            ("Quelle consommation en 2025 ?", PERIOD_MESSAGE),
        ]
        with patch("agent.run_analysis", new_callable=AsyncMock) as analyse:
            for question, expected in cases:
                with self.subTest(question=question):
                    self.assertEqual(await run_agent(question, "tests", use_memory=False), (expected, []))
            analyse.assert_not_awaited()

    async def test_memory_isolation(self):
        question = "Compare janvier et juillet 2024 sur la consommation."
        followup = "Et lequel de ces deux mois avait la consommation la plus élevée ?"
        params = {"period_a": "2024-01", "period_b": "2024-07", "metric": "consommation"}
        output = "Valeurs vérifiées"
        trace = [{"outil": "compare_periods", "valide": True, "paramètres": params, "sortie": output}]
        with patch("agent.run_analysis", new_callable=AsyncMock, return_value=(output, trace)) as analyse:
            await run_agent(question, "memory-on")
            self.assertEqual(await run_agent(followup, "memory-on", use_memory=False), (FOLLOWUP_MESSAGE, []))
            self.assertEqual(await run_agent(followup, "another-thread"), (FOLLOWUP_MESSAGE, []))
            self.assertEqual(await run_agent(followup, "memory-on"), (output, trace))
            self.assertEqual(analyse.await_count, 2)
            self.assertIn("2024-01 et 2024-07", analyse.await_args.args[0])

    def test_population_not_reclassified_by_memory(self):
        state = {"question": "Et la population de Tokyo ?", "periods": ["2024"]}
        self.assertEqual(guard_input(state)["route"], "hors_périmètre")

    def test_short_month_followup_and_seasonal_default(self):
        question = {"question": "Et en juillet ?"}
        self.assertEqual(guard_input(question)["route"], "ambiguë")
        state = {**question, "periods": ["2024-01"], "monthly_tool": "consumption_monthly"}
        result = guard_input(state)
        self.assertEqual(result["route"], "périmètre")
        self.assertIn("consommation électrique moyenne en juillet 2024", result["resolved"])
        seasonal = {"question": "Les pics de consommation sont-ils différents en été et en hiver ?"}
        self.assertEqual(guard_input(seasonal)["route"], "périmètre")

    def test_explicit_duration_takes_precedence_over_memory(self):
        question = "Et la consommation sur les deux dernières années ?"
        result = guard_input({"question": question, "periods": ["2022"]})
        self.assertEqual(result["route"], "périmètre")
        self.assertEqual(result["resolved"], question)

    def test_year_followup_preserves_the_filiere_and_requires_context(self):
        state = {"question": "Et en 2024 ?"}
        self.assertEqual(guard_input(state)["route"], "ambiguë")
        resolved = guard_input({**state, "filiere": "Nucléaire", "periods": ["2022"]})["resolved"]
        self.assertEqual(explicit_call(resolved), ("production_mix", {"year": 2024, "filiere": "Nucléaire"}))

    def test_cross_year_dates_and_carbon_evolution(self):
        tests = [
            ("Compare la consommation de janvier 2023 et février 2024.",
             {"period_a":"2023-01", "period_b":"2024-02", "metric":"consommation"}),
            ("Comment a évolué l'intensité carbone entre 2022 et 2024 ?",
             {"period_a":"2022", "period_b":"2024", "metric":"co2"}),
        ]
        for question, params in tests:
            self.assertEqual(explicit_call(question), ("compare_periods", params))

    def test_recognizes_measure_words_without_confusing_forecast_and_actual(self):
        self.assertEqual(explicit_call("Demande en électricité en septembre 2023 ?"),
                         ("consumption_monthly", {"year": 2023, "months": [9]}))
        self.assertEqual(explicit_call("Performances des prévisions de consommation en juin 2022 ?"),
                         ("forecast_accuracy", {"period": "2022-06"}))
        self.assertEqual(explicit_call("Poids du photovoltaïque dans le mix en 2024 ?"),
                         ("production_mix", {"year": 2024, "filiere": "Solaire"}))

    def test_rejects_named_region_but_accepts_france(self):
        self.assertEqual(guard_input({"question": "Consommation en France en mai 2024 ?"})["route"],
                         "périmètre")
        self.assertEqual(guard_input({"question": "Consommation à Lyon en mai 2024 ?"})["route"],
                         "hors_périmètre")


class ResultTests(unittest.TestCase):
    def test_seasonal_peaks(self):
        result = seasonal_peaks("2022-2024")
        self.assertIn("Hiver :", result)
        self.assertIn("Été :", result)
        self.assertIn("Écart hiver moins été :", result)

    def test_nuclear_share_and_carbon_against_reference(self):
        self.assertIn("62.89 %", production_mix(2022, "Nucléaire"))
        self.assertIn("67.27 %", production_mix(2024, "Nucléaire"))
        self.assertNotIn("Gaz", production_mix(2024, "Nucléaire"))
        self.assertIn("indisponible", production_mix(2024, "Fioul inventé"))
        result = compare_periods("2022", "2024", "co2")
        self.assertIn("52.39", result)
        self.assertIn("18.99", result)
        self.assertIn("-33.40", result)

    def test_invalid_parameters(self):
        for result in (consumption_monthly(2024, [13]), forecast_accuracy("2024-13"),
                       forecast_accuracy("2025"), compare_periods("2024", "2024", "co2")):
            self.assertIn("indisponible", result)

    def test_comparison_against_reference(self):
        result = compare_periods("2024-01", "2024-07", "consommation")
        for expected in ("65.27 GW", "43.65 GW", "-21.62 GW", "Maximum : 2024-01"):
            self.assertIn(expected, result)
        self.assertNotIn("17.62", result)

    def test_consumption_average_for_multiple_years(self):
        self.assertEqual(consumption_monthly(years=[2022, 2023, 2024]),
                         "Consommation moyenne, 2022, 2023, 2024 (GW)\nEnsemble: 50.40")
        for args in ({"years": [2025]}, {"years": []}, {"year": 2024, "years": [2023]},
                     {"months": [1], "years": [2023]}):
            self.assertIn("indisponible", consumption_monthly(**args))

    def test_forecast_formulas(self):
        data = pd.DataFrame({"consommation_mw": [100, 200], "prévision_j1_mw": [90, 220],
                             "prévision_j_mw": [100, 200]})
        scores = forecast_scores(data).set_index("Horizon")
        self.assertEqual(scores.at["J-1", "MAE (MW)"], 15)
        self.assertAlmostEqual(scores.at["J-1", "RMSE (MW)"], 250 ** 0.5)
        self.assertEqual(scores.at["J-1", "Biais (MW)"], 5)

    def test_no_model_numbers_and_reject_invalid_results(self):
        question = "Compare janvier et juillet 2024 sur la consommation."
        call = {"name": "compare_periods", "args": {"period_a": "2024-01", "period_b": "2024-07",
                                                  "metric": "consommation"}, "id": "call-1"}
        official = compare_periods(**call["args"])
        start = [HumanMessage(content=question), AIMessage(content="", tool_calls=[call])]
        end = AIMessage(content="Écart inventé de 17.62 GW et de 999 GW.")
        for data, expected in [(official, official), (official.replace("21.62", "inf"), RESULT_MESSAGE),
                               ("17.62 GW", RESULT_MESSAGE)]:
            result = ToolMessage(content=data, name=call["name"], tool_call_id=call["id"])
            self.assertEqual(verified_steps(question, [*start, result, end])[0]["sortie"], expected)
        self.assertEqual(verified_steps(question, [*start, end]), [])


class StreamlitTests(unittest.TestCase):
    def test_display_history_is_not_passed(self):
        with patch("agent.run_agent", new_callable=AsyncMock, return_value=("OK", [])) as agent:
            app = AppTest.from_file(str(ROOT / "app.py")).run()
            self.assertFalse(app.exception)
            app.chat_input[0].set_value("Une première question").run()
            original_thread = app.session_state.thread_id
            app.sidebar.toggle[0].set_value(False).run()
            app.chat_input[0].set_value("Et après ?").run()
            args, kwargs = agent.await_args
            self.assertEqual(args, ("Et après ?", app.session_state.thread_id))
            self.assertEqual(kwargs, {"use_memory": False})
            self.assertEqual(len(app.session_state.conversation), 2)
            self.assertNotEqual(app.session_state.thread_id, original_thread)
            app.sidebar.button[0].click().run()
            self.assertEqual(app.session_state.conversation, [])


if __name__ == "__main__":
    unittest.main()
