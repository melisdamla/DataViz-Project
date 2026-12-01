"""Verification of requested dashboards through the real agent, MCP and Streamlit."""
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from streamlit.testing.v1 import AppTest

from agent import (
    CLARIFY_MESSAGE, PERIOD_MESSAGE, RESULT_MESSAGE, duration_years, requested_periods, run_agent,
    visualization_calls,
)
from eco2mix_data import ROOT
from viz import dashboard_figure, dashboard_path


class DashboardTests(unittest.IsolatedAsyncioTestCase):
    def check_html(self, step, expected):
        self.assertEqual(step["outil"], "make_dashboard")
        self.assertEqual(step["paramètres"], expected)
        target = dashboard_path(step["sortie"])
        self.assertIsNotNone(target)
        self.assertTrue(target.is_file())
        html = target.read_text(encoding="utf-8")
        for token in ("Plotly.newPlot", '"xaxis2"', '"yaxis2"'):
            self.assertIn(token, html)

    async def test_direct_graph_and_followup_with_or_without_memory(self):
        thread = uuid4().hex
        _, steps = await run_agent("Trace la courbe de la consommation en février 2024.", thread)
        self.assertEqual([step["outil"] for step in steps],
                         ["describe_dataset", "consumption_monthly", "make_dashboard"])
        expected = {"periods": ["2024-02"], "view": "consommation"}
        self.check_html(steps[-1], expected)
        request = "Représente ces résultats graphiquement."
        _, replay = await run_agent(request, thread)
        self.assertEqual(len(replay), 1)
        self.check_html(replay[0], expected)
        self.assertNotEqual(steps[-1]["sortie"], replay[0]["sortie"])
        self.assertEqual(await run_agent(request, thread, use_memory=False), (CLARIFY_MESSAGE, []))
        self.assertEqual(await run_agent(request, uuid4().hex), (CLARIFY_MESSAGE, []))

    async def test_cross_year_comparison_keeps_both_indicators(self):
        thread = uuid4().hex
        _, numeral = await run_agent("Compare la consommation et le CO₂ de janvier 2023 et février 2024.", thread)
        self.assertTrue(numeral[-1]["valide"])
        _, steps = await run_agent("Dessine un graphique de ces résultats.", thread)
        self.check_html(steps[-1], {"periods": ["2023-01", "2024-02"], "view": "consommation_et_co2"})

    async def test_monthly_production_for_a_single_filiere(self):
        _, steps = await run_agent("Diagramme de la part du solaire en avril 2024.", uuid4().hex)
        self.assertEqual(steps[1]["paramètres"], {"year": 2024, "month": 4, "filiere": "Solaire"})
        self.check_html(steps[-1], {"periods": ["2024-04"], "view": "production", "filiere": "Solaire"})
        fig = dashboard_figure(**steps[-1]["paramètres"])
        self.assertEqual({trace.x[0] for trace in fig.data}, {"Solaire"})
        self.assertLess(fig.data[1].y[0], 100)

    async def test_seasonal_graph_and_invalid_period(self):
        _, steps = await run_agent("Visualise les pics de consommation en été et en hiver.", uuid4().hex)
        self.check_html(steps[-1], {"periods": ["2022-2024"], "view": "pointes_saisonnières"})
        _, steps = await run_agent("Graphique du CO₂ en 2025.", uuid4().hex)
        self.assertEqual(steps, [])

    async def test_unverified_values_cannot_generate_a_dashboard(self):
        failure = {"outil": "co2_monthly", "paramètres": {"year": 2024},
                   "sortie": RESULT_MESSAGE, "valide": False}
        thread = uuid4().hex
        with patch("agent.run_analysis", new_callable=AsyncMock, return_value=(RESULT_MESSAGE, [failure])), \
             patch("agent.make_dashboard") as dashboard:
            dashboard.ainvoke = AsyncMock()
            self.assertEqual(await run_agent("Visualise le CO₂ en 2024.", thread),
                             (RESULT_MESSAGE, [failure]))
            self.assertEqual(await run_agent("Représente ces résultats graphiquement.", thread),
                             (CLARIFY_MESSAGE, []))
            dashboard.ainvoke.assert_not_awaited()

    def test_multi_year_requests_keep_all_requested_years(self):
        calls = visualization_calls("Visualise la consommation électrique de 2022 à 2024.")
        self.assertEqual(calls, [("consumption_monthly", {"year": year}) for year in (2022, 2023, 2024)])
        calls = visualization_calls("Trace le taux de CO₂ de 2023-07 et 2024-04.")
        self.assertEqual(calls, [("co2_monthly", {"year": 2023, "months": [7]}),
                                 ("co2_monthly", {"year": 2024, "months": [4]})])
        self.assertEqual(visualization_calls("Visualise le CO₂ à partir des données de mars 2024."),
                         [("co2_monthly", {"year": 2024, "months": [3]})])
        self.assertEqual(visualization_calls("Donne la consommation de mai 2024 sans graphique."), [])

    async def test_co2_spellings_and_full_coverage_dashboard(self):
        thread = uuid4().hex
        plain, plain_steps = await run_agent("Quel est le taux de CO2 en novembre 2023 ?", thread)
        subscript, subscript_steps = await run_agent("Quel est le taux de CO₂ en novembre 2023 ?", thread)
        self.assertIn("2023-11: 30.66", plain)
        self.assertEqual(plain, subscript)
        self.assertEqual(plain_steps, subscript_steps)
        self.assertEqual(await run_agent("Co2, 2023 jusqu'à 2025", thread), (PERIOD_MESSAGE, []))
        question = "Affiche le dashboard de consommation CO2 de 3 ans"
        _, steps = await run_agent(question, thread)
        self.check_html(steps[-1], {"periods": ["2022", "2023", "2024"], "view": "consommation_et_co2"})
        _, steps = await run_agent("Affiche le dashboard de CO2 de 2 ans", thread)
        self.assertEqual([step["paramètres"] for step in steps[1:-1]], [{"year": 2023}, {"year": 2024}])
        self.check_html(steps[-1], {"periods": ["2023", "2024"], "view": "co2"})
        self.assertEqual(await run_agent("Dashboard du mix des 5 dernières années", thread),
                         ("Le jeu couvre 3 ans, de 2022 à 2024.", []))

    def test_relative_duration_uses_dataset_years(self):
        cases = {
            "Graphique du CO2 sur un an": ["2024"],
            "Dashboard du mix sur deux ans": ["2023", "2024"],
            "Graphique sur les deux dernières années": ["2023", "2024"],
            "Dashboard CO₂ de 3 ans": ["2022", "2023", "2024"],
            "Courbe de consommation sur 0 an": [],
            "Diagramme sur quatre ans": [],
            "Dashboard de CO₂ en 2022": ["2022"],
            "Janvier des deux dernières années": ["2023-01", "2024-01"],
            "Janvier et février sur deux ans": ["2023-01", "2023-02", "2024-01", "2024-02"],
            "Et laquelle de ces deux années avait le plus de CO₂ ?": [],
        }
        for request, periods in cases.items():
            with self.subTest(request=request):
                self.assertEqual(requested_periods(request), periods)
        self.assertEqual(duration_years("Sur une derniere année"), 1)
        self.assertIsNone(duration_years("Sur 1,5 ans"))
        self.assertIsNone(duration_years("Sur +2 ans"))

    def test_streamlit_shows_followup_dashboard_and_trace(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=75).run()
        app.chat_input[0].set_value("Quel est le taux de CO₂ en novembre 2023 ?").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.get("iframe"))
        app.chat_input[0].set_value("Représente ces résultats graphiquement.").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("iframe")), 1)
        self.assertIn("make_dashboard", [text.value for text in app.text])
        self.check_html(app.session_state.conversation[-1][2][-1],
                        {"periods": ["2023-11"], "view": "co2"})
