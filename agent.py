"""Agent ReAct. Python impose l’ordre et restitue directement les calculs des outils."""
import re
import sys
from contextlib import asynccontextmanager
from tempfile import TemporaryFile
from typing import Literal, TypedDict
# Orchestration, sélection des outils, validation des résultats,
# mémoire conversationnelle et préparation du plan de visualisation.
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from mcp import ClientSession, StdioServerParameters, stdio_client
from openai import APIError

from eco2mix_data import FILIÈRES, ROOT, YEARS
from viz import dashboard_path, make_dashboard

# Instructions transmises au LLM uniquement lorsque le chemin ReAct est utilisé.
# Le LLM doit comprendre la demande, sélectionner un outil MCP et proposer
# ses paramètres. Les calculs numériques sont effectués par Python.

SYSTEM_PROMPT = """Tu sélectionnes un outil pour des données électriques de France, 2022–2024.
Python a déjà appelé describe_dataset. Tu ne fais aucun calcul et tu ne rédiges aucun chiffre.
Utilise compare_periods pour deux périodes à comparer (AAAA ou AAAA-MM), avec metric
consommation, co2, production ou consommation_et_co2. Pour « ces deux mois », recopie les
deux périodes du dernier appel de comparaison. Pour une question sur la consommation seule,
prends metric consommation. Exemple : janvier et juillet 2024 donnent 2024-01 et 2024-07.
Pour une demande de consommation ou CO₂ sur des mois d’une même année, fournis leurs numéros.
Utilise forecast_accuracy pour la précision des prévisions (period 2022-2024 pour l’ensemble).
Pour un mix, utilise production_mix. Pour un dashboard général, utilise consumption_monthly.
Pour une question hors du périmètre ou une période ambiguë, n’appelle aucun outil de données."""

# Messages prédéfinis pour les refus, les demandes de clarification
# et les erreurs de validation. Ces réponses ne nécessitent pas le LLM.
SCOPE_MESSAGE = ("Cette question est hors périmètre. Je traite les données électriques "
                 "de la France de 2022 à 2024 : consommation, production, CO₂ et prévisions.")
CLARIFY_MESSAGE = "Peux-tu préciser l’indicateur et la période à analyser (année et, si utile, mois) ?"
FOLLOWUP_MESSAGE = "Quels sont les deux mois ou périodes à comparer ? Indique aussi l’année."
PERIOD_MESSAGE = "Période indisponible. Les années couvertes vont de 2022 à 2024."
RESULT_MESSAGE = "Le résultat de l’outil n’a pas pu être validé. Aucun chiffre de ce résultat n’est affiché."
# Correspondance entre les noms des mois et leurs numéros.
# Exemple : MONTHS.index("janvier") + 1 donne 1.
MONTHS = ("janvier", "février", "mars", "avril", "mai", "juin", "juillet",
          "août", "septembre", "octobre", "novembre", "décembre")
# Expressions régulières permettant de reconnaître les indicateurs demandés.
# Elles servent à interpréter certaines questions de manière déterministe,
# sans solliciter le LLM.
DEMAND = r"consommation|consommé\w*|demande (?:électrique|en électricité)"
CARBON = r"co[₂2]|carbone"
MIX = r"\b(?:mix|parts?|proportions?|poids|filières?)\b|production (?:par|du|de|des)"
FORECAST_SCORE = r"\bMAE\b|\bRMSE\b|biais|(?:précision|performances?|erreurs?) des? prévisions?"
# Détecte une demande de visualisation : graphique, courbe, dashboard, etc.
VISUAL = re.compile(r"\b(?:dashboards?|tableau de bord|graphi\w*|visualis\w*|courbes?|"
                    r"diagrammes?|repr[ée]sent(?:e|er|ez)|trac(?:e|er|ez)|dessin(?:e|er|ez))\b", re.I)
# Détecte une référence aux résultats d'une analyse précédente.
# Exemple : "Affiche un graphique de ces résultats".
VISUAL_REFERENCE = re.compile(r"\b(?:ces résultats|des résultats précédents|les résultats précédents|"
                              r"les mêmes données|ça|cela|ci-dessus)\b", re.I)
# Regroupe les thèmes pris en charge par l'assistant.
TOPIC = rf"{DEMAND}|{CARBON}|production|filière|nucléaire|hydraulique|hydroélectricité|éolien|solaire|mix|prévision|\bMAE\b|\bRMSE\b|biais|dashboard|tableau de bord|émissions?"
# Détecte les questions de suivi qui dépendent du contexte conversationnel.
# Exemple : "Et en 2024 ?" ou "Et pour ces deux mois ?".
FOLLOWUP = r"\b(?:ces|les) deux (?:mois|périodes|années)\b|^\s*et\b"
MONTH_PATTERN = r"\b(" + "|".join(MONTHS) + r")\b"
# Détecte une intention de comparaison entre deux périodes.
COMPARISON = r"\bcompar\w*\b|\bévolu\w*\b|\bécart\b|plus (?:élevée?|faible)|\bdifférence\b|\b(?:baisse|hausse|diminué|augmenté|progressé|reculé)\b"
# Associe les outils mensuels à leur indicateur métier pour reformuler
# les questions de suivi à partir de l'état mémorisé.
MONTHLY_TOPICS = {"consumption_monthly": "consommation électrique moyenne",
                  "co2_monthly": "taux moyen de CO₂"}
# Détecte une demande de comparaison des pointes de consommation
# entre l'été et l'hiver.
SEASONAL_PEAK = re.compile(r"(?=.*\b(?:pics?|pointes?|maxim(?:um|ale?))\b)(?=.*(?:consommation|demande))"
                           r"(?=.*\bété\b)(?=.*\bhiver\b)", re.I)
# Associe différentes formulations aux noms normalisés des filières.
# Exemple : "photovoltaïque" correspond à la filière "Solaire".
FILIERE_ALIASES = {"Hydraulique": r"hydroélectric\w*|hydrauliques?",
                   "Éolien": r"[ée]olien\w*", "Solaire": r"solaires?|photovoltaïque\w*"}

# Avant memory = MemorySaver() :
# Checkpointer de LangGraph : sauvegarde les états intermédiaires en RAM.
# Le thread_id permet de retrouver le contexte de la même conversation
# lors d'une nouvelle invocation du workflow.
# Cette mémoire n'est pas persistante après un redémarrage du processus.
memory = MemorySaver()


# Structure de l'état partagé entre les nœuds du workflow LangGraph.
# Chaque nœud peut lire l'état courant et retourner les champs à modifier.
# LangGraph intègre ces modifications dans l'état partagé.
# total=False : les clés peuvent être absentes du dictionnaire.
class AgentState(TypedDict, total=False):
    # Question originale saisie par l'utilisateur dans Streamlit.
    question: str 
    # Destination choisie par guard_input selon la validité de la demande.
    route: Literal["périmètre", "hors_périmètre", "ambiguë", "visualisation"]
    # Question utilisée pour l'analyse, éventuellement reformulée à partir
    # du contexte conversationnel.
    resolved: str
    # Périodes retenues lors de la dernière analyse valide.
    # Exemple : ["2024-01", "2024-07"].
    periods: list[str]
    # Outil mensuel mémorisé pour conserver l'indicateur lors d'une question
    # de suivi. Exemple : "consumption_monthly".
    monthly_tool: str
    # Filière mémorisée pour conserver le sujet d'une question de suivi.
    # Exemple : "Nucléaire" lors d'une demande "Et en 2024 ?".
    filiere: str | None
    # Message expliquant pourquoi la demande est refusée ou ambiguë.
    reason: str
    # Réponse destinée à l'utilisateur, construite à partir des outils
    # ou des messages prédéfinis.
    answer: str
    # Traces des appels d'outils du tour courant : nom, paramètres, sortie
    # et, pour les outils d'analyse, statut de validation et source.
    steps: list[dict]
    # Plan de visualisation construit à partir des paramètres des outils.
    # Exemple : {"periods": ["2024-05"], "view": "prévisions"}.
    # Peut être réutilisé lors d'une demande de graphique ultérieure.
    dashboard: dict | None
    # Booléen utilisé après l'analyse pour décider si le workflow doit
    # exécuter le nœud visualisation ou se terminer.
    render: bool


# Détecte une demande explicite de visualisation avec des regex.
# Prend également en compte certaines négations comme "sans graphique".
# Retourne True si une visualisation est demandée, False sinon.
def wants_dashboard(question):
    return bool(VISUAL.search(question) and not re.search(
        r"\bsans\s+(?:(?:un|de)\s+)?(?:graphique|dashboard|visualisation|tableau de bord)\b|"
        r"\bpas\s+(?:de\s+)?(?:graphique|dashboard|visualisation|tableau de bord)\b",
        question, re.I
    ))

# Correspondance entre les nombres écrits en lettres et les entiers.
def duration_years(question):
    """Lit une durée en années, sans l’assimiler à une année civile."""
    numbers = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5}
    duration = re.search(
        r"(?<![\d,.+-])\b(\d{1,4}|un|une|deux|trois|quatre|cinq)\s+"
        r"(?:derni[eè]res?\s+)?(?:ans?|années?)\b",
        question, re.I,
    )
    if not duration or re.search(r"\bces\s+$", question[:duration.start()], re.I):
        return None
    value = duration[1].lower()
    return int(value) if value.isdecimal() else numbers[value]

# Extrait une durée exprimée en années, en chiffres ou en lettres.
# Exemple : "trois ans" retourne 3.
# Une durée est différente d'une année civile comme 2024.
def requested_periods(question):
    """Lit les périodes dans leur ordre d’apparition, sans confondre deux années."""
    years = re.findall(r"\b(?:19|20)\d{2}\b", question)
    if not years:
        duration = duration_years(question)
        if duration is not None and 1 <= duration <= len(YEARS):
            months = list(dict.fromkeys(MONTHS.index(month) + 1
                                        for month in re.findall(MONTH_PATTERN, question.lower())))
            if months:
                return [f"{year}-{month:02d}" for year in YEARS[-duration:] for month in months]
            return [str(year) for year in YEARS[-duration:]]
    shared_year = years[0] if len(set(years)) == 1 else None
    pattern = (MONTH_PATTERN + r"(?:\s+((?:19|20)\d{2}))?|"
               r"\b((?:19|20)\d{2}(?:-\d{2})?)\b")
    periods = []
    for month, year, numeric in re.findall(pattern, question.lower()):
        if month:
            year = year or shared_year
            if not year:
                return []
            value = f"{year}-{MONTHS.index(month) + 1:02d}"
        else:
            value = numeric
        periods.append(value)
    return list(dict.fromkeys(value for value in periods
                              if not (len(value) == 4 and any(p.startswith(value + "-") for p in periods))))


# Premier nœud du workflow LangGraph.
# Vérifie le périmètre métier, géographique et temporel de la demande.
# Résout également les références au contexte conversationnel.
# Cette étape intervient avant toute connexion au serveur MCP ou au LLM.
# Elle détermine la route à suivre : analyse, refus, clarification
# ou visualisation directe.
def guard_input(state: AgentState):
    """Décide avant toute connexion au serveur ou au modèle."""
    question = state["question"].strip()
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", question))
    # Refuse les années qui ne sont pas couvertes par le dataset (2022-2024).
    if any(int(year) not in YEARS for year in years):
        return {"route": "hors_périmètre", "reason": PERIOD_MESSAGE}
    # Détecte certains sujets et pays non pris en charge par l'assistant.
    # Exemple : une demande sur la consommation électrique en Allemagne.
    if re.search(r"population|capitale|recette|cours de bourse|prix|tarif|coût|météo|football|"
                 r"\b(?:tokyo|japon|allemagne|espagne|italie|belgique|portugal|suisse|"
                 r"royaume-uni|angleterre|canada|états-unis|chine|europe|monde)\b", question, re.I):
        return {"route": "hors_périmètre", "reason": SCOPE_MESSAGE}
    # Contrôle heuristique des noms de lieux présents dans la question.
    # Les noms de mois, de filières et d'indicateurs restent autorisés.
    places = re.findall(r"(?i:\b(?:en|à|au|aux|de|du)\s+)([A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+)", question)
    allowed = {"france", "métropole", "électricité", "consommation", "production",
               "prévision", "prévisions", "j", *MONTHS, *(name.lower() for name in FILIÈRES.values())}
    if any(place.lower() not in allowed for place in places):
        return {"route": "hors_périmètre", "reason": SCOPE_MESSAGE}

    # Identifie le sujet, l'intention de suivi, les périodes mémorisées
    # et le besoin éventuel de visualisation.
    topic = re.search(TOPIC, question, re.I)
    followup = re.search(FOLLOWUP, question, re.I)
    periods = state.get("periods", [])
    visual = wants_dashboard(question)
    duration = duration_years(question) if (topic or visual) and not years else None
   
    # Vérifie que la durée demandée est compatible avec la couverture
    # temporelle du dataset.
    if duration is not None:
        if duration == 0:
            return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
        if duration > len(YEARS):
            return {"route": "hors_périmètre",
                    "reason": f"Le jeu couvre {len(YEARS)} ans, de {YEARS[0]} à {YEARS[-1]}."}
    # Une demande reconnue de comparaison des pointes saisonnières
    # peut être traitée sur l'ensemble du dataset sans année explicite.
    if SEASONAL_PEAK.search(question):
        return {"route": "périmètre", "resolved": question}
    if re.search(r"\b(?:19|20)\d{2}-(?:00|1[3-9]|[2-9]\d)\b", question):
        return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
    if visual and not years and duration is None and (VISUAL_REFERENCE.search(question) or re.fullmatch(
        r"(?:fais|affiche|crée|trace|génère)\s+(?:un|le)\s+(?:graphique|dashboard|tableau de bord)[ ?!.]*",
        question, re.I
    )) and not re.search(
        rf"{DEMAND}|{CARBON}|production|mix|filière|prévision|biais", question, re.I
    ):
        if state.get("dashboard"):
            return {"route": "visualisation", "answer": "", "steps": []}
        return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
    # Détecte une question de suivi contenant uniquement une nouvelle année.
    # Exemple : "Et en 2024 ?".
    year_only = re.fullmatch(r"(?:et\s+)?(?:(?:en|pour)\s+)?((?:19|20)\d{2})\s*[?.!]*", question, re.I)
    # Conserve la filière précédemment analysée et remplace l'année.
    # Exemple : après une question sur le nucléaire en 2022,
    # reformule "Et en 2024 ?" en une question complète sur le nucléaire.
    # Cette résolution du contexte est effectuée par Python, pas par le LLM.
    if year_only and state.get("filiere"):
        return {"route": "périmètre",
                "resolved": f"Quelle est la part de la filière {state['filiere']} en {year_only[1]} ?"}
    if year_only and len(periods) == 1 and state.get("monthly_tool") in MONTHLY_TOPICS:
        label = MONTHLY_TOPICS[state["monthly_tool"]]
        period = year_only[1] + periods[0][4:]
        return {"route": "périmètre", "resolved": f"Quelle est la valeur de {label} pour {period} ?"}
    # Détecte une question de suivi portant uniquement sur un mois.
    # Exemple : "Et en juillet ?".
    month = re.fullmatch(r"(?:et\s+)?(?:(?:en|pour)\s+)?" + MONTH_PATTERN
                         + r"(?:\s+(?:19|20)\d{2})?\s*[?.!]*", question, re.I)
    # Réutilise l'indicateur et l'année mémorisés lorsque le contexte
    # permet d'identifier une période sans ambiguïté.
    if month:
        remembered_years = {period[:4] for period in periods}
        selected_years = years or remembered_years
        monthly_tool = state.get("monthly_tool")
        if monthly_tool in MONTHLY_TOPICS and len(selected_years) == 1:
            label = MONTHLY_TOPICS[monthly_tool]
            return {"route": "périmètre",
                    "resolved": f"Quelle est la valeur de {label} en {month[1]} {next(iter(selected_years))} ?"}
        return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
    # Résout les références aux périodes précédemment mémorisées.
    # Exemple : "Et le CO2 pour ces deux mois ?".
    # Ajoute les périodes à la question avant de lancer l'analyse.
    if not years and followup and duration is None:
        # « Ces deux mois » désigne les périodes enregistrées au dernier calcul valide.
        named_pair = re.search(r"(?:ces|les) deux", question, re.I)
        if topic and periods and (not named_pair or len(periods) == 2):
            joined = " et ".join(periods)
            return {"route": "périmètre", "resolved": f"{question} Périodes : {joined}.",
                    "answer": "", "steps": []}
        return {"route": "ambiguë", "reason": FOLLOWUP_MESSAGE if named_pair else CLARIFY_MESSAGE}
    # Vérifie que la question contient un sujet reconnu et des périodes
    # exploitables avant de l'envoyer vers le nœud analyse.
    requested = requested_periods(question)
    if (topic or visual) and requested:
        if re.search(COMPARISON, question, re.I) and len(requested) < 2:
            if not re.search(r"prévision|\bMAE\b|\bRMSE\b|biais", question, re.I):
                return {"route": "ambiguë", "reason": FOLLOWUP_MESSAGE}
        if re.search(r"émissions?", question, re.I) and not re.search(CARBON, question, re.I):
            return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
        return {"route": "périmètre", "resolved": question, "answer": "", "steps": []}
    if topic or years or visual or re.search(r"bilan|comparer|électri|énergie|montre", question, re.I):
        return {"route": "ambiguë", "reason": CLARIFY_MESSAGE}
    # Demande une clarification lorsque des informations nécessaires manquent.
    # Refuse les demandes qui ne correspondent pas au périmètre reconnu.
    return {"route": "hors_périmètre" if question else "ambiguë",
            "reason": SCOPE_MESSAGE if question else CLARIFY_MESSAGE}


# Configure le client MCP utilisé pour découvrir et appeler les outils métier.
# L'application cliente et le serveur MCP sont exécutés dans deux processus
# Python distincts sur la même machine.
# MCP standardise leurs échanges et permet de réutiliser les outils
# indépendamment de l'interface Streamlit.
def mcp_client():
    # Le client lance le serveur dans un processus Python séparé et communique via stdin/stdout.
    return MultiServerMCPClient({
        "eco2mix": {
            "command": sys.executable,
            "args": [str(ROOT / "mcp_eco2mix_server.py")],
            "transport": "stdio", # (stdin/stdout), avec des messages au format JSON-RPC.
        }
    })


@asynccontextmanager
async def mcp_session():
    # Sous Jupyter, stderr peut être un flux sans descripteur de fichier.
    # Le SDK MCP doit pouvoir transmettre ce flux au sous-processus.
    try:
        sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        connection = mcp_client().connections["eco2mix"]
        params = StdioServerParameters(command=connection["command"], args=connection["args"])
        with TemporaryFile(mode="w+t", encoding="utf-8") as errlog:
            async with stdio_client(params, errlog=errlog) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    yield session
    else:
        async with mcp_client().session("eco2mix") as session:
            yield session


# Normalise les différents formats de réponse des outils en texte.
# Une sortie peut être une chaîne, une liste de blocs de contenu
# ou un objet message contenant un attribut content.
def message_text(message):
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        return "\n".join(block["text"] for block in message
                         if isinstance(block, dict) and block.get("type") == "text")
    return message_text(message.content)


# Construit ou corrige les paramètres d'un outil à partir de la question.
# Les informations explicitement fournies par l'utilisateur sont prioritaires.
# Dans le chemin ReAct, cette fonction permet notamment de corriger
# certaines erreurs de paramètres proposées par le LLM avant l'exécution.
def tool_args(question, tool_name, args):
    """Préserve une année et des mois explicitement nommés dans la question."""
    args = args.copy()
    years = list(dict.fromkeys(re.findall(r"\b20\d{2}\b", question)))
    # Utilise l'année explicitement demandée ou l'ensemble de la période couverte.
    if tool_name == "seasonal_peaks":
        args["period"] = years[0] if len(years) == 1 else "2022-2024"
    # Identifie la filière mentionnée et normalise son nom à partir des alias.
    if tool_name == "production_mix":
        filiere = next((name for name in FILIÈRES.values()
                        if re.search(r"\b(?:" + FILIERE_ALIASES.get(name, re.escape(name))
                                     + r")\b", question, re.I)), None)
        if filiere:
            args["filiere"] = filiere
    iso_periods = list(dict.fromkeys(re.findall(
        r"\b(?:19|20)\d{2}-(?:0[1-9]|1[0-2])\b", question
    )))
    months = list(dict.fromkeys(
        MONTHS.index(month) + 1
        for month in re.findall(r"\b(" + "|".join(MONTHS) + r")\b", question.lower())
    ))
    if len(years) == 1:
        year = years[0]
        if tool_name in {"consumption_monthly", "co2_monthly", "production_mix"}:
            args["year"] = int(year)
            if months and tool_name != "production_mix":
                args["months"] = months
        elif tool_name == "forecast_accuracy":
            iso = re.search(r"\b" + year + r"-\d{2}\b", question)
            if len(months) == 1:
                args["period"] = f"{year}-{months[0]:02d}"
            elif not months:
                args["period"] = iso.group() if iso else year
        elif tool_name == "compare_periods" and len(months) == 2:
            args["period_a"], args["period_b"] = [f"{year}-{month:02d}" for month in months]
    if (tool_name == "compare_periods" and "consommation" in question.lower()
            and re.search(r"co[₂2]|carbone", question, re.I)):
        args["metric"] = "consommation_et_co2"
    if tool_name == "compare_periods" and len(iso_periods) == 2:
        args["period_a"], args["period_b"] = iso_periods
    elif tool_name == "compare_periods" and len(years) == 2 and not months and not iso_periods:
        args["period_a"], args["period_b"] = years
    elif tool_name in {"consumption_monthly", "co2_monthly"} and len(years) == 1 and iso_periods:
        args["months"] = [int(period[-2:]) for period in iso_periods]
    if tool_name == "compare_periods":
        periods = requested_periods(question)
        if len(periods) == 2:
            args["period_a"], args["period_b"] = periods
        if re.search(CARBON, question, re.I):
            args["metric"] = ("consommation_et_co2"
                              if re.search(DEMAND, question, re.I) else "co2")
        elif re.search(DEMAND, question, re.I):
            args["metric"] = "consommation"
        elif re.search(r"production", question, re.I):
            args["metric"] = "production"
    return args


# Construit un plan de visualisation à partir des outils réellement exécutés.
# Réutilise leurs périodes et leurs indicateurs pour assurer la cohérence
# entre les résultats de l'analyse et le dashboard.
def dashboard_request(question, steps):
    """Récupère la période et la vue à partir des paramètres des outils exécutés."""
    # Correspondance entre les noms des outils MCP et les vues Plotly disponibles.
    views = {"consumption_monthly": "consommation", "co2_monthly": "co2",
             "production_mix": "production", "forecast_accuracy": "prévisions"}
    periods = []
    found_views = set()
    # Parcourt les traces des outils d'analyse et récupère leurs paramètres.
    for step in steps:
        name, args = step["outil"], step["paramètres"]
        if name == "compare_periods":
            periods.extend([args["period_a"], args["period_b"]])
            found_views.add(args["metric"])
        elif name == "forecast_accuracy":
            selected = args["period"]
            periods.extend(map(str, YEARS) if selected == "2022-2024" else [selected])
            found_views.add(views[name])
        elif name == "seasonal_peaks":
            periods.append(args["period"])
            found_views.add("pointes_saisonnières")
        elif name == "production_mix":
            year = args["year"]
            month = args.get("month")
            periods.append(f"{year}-{month:02d}" if month else str(year))
            found_views.add("production")
        elif name == "consumption_monthly" and "years" in args:
            periods.extend(map(str, args["years"]))
            found_views.add("consommation")
        elif name in views:
            year = args["year"]
            months = args.get("months")
            periods.extend([f"{year}-{month:02d}" for month in months] if months else [str(year)])
            found_views.add(views[name])
    if found_views == {"consommation", "co2"} or "consommation_et_co2" in found_views:
        view = "consommation_et_co2"
    elif found_views == {"co2", "production"}:
        view = "co2_et_production"
    elif len(found_views) == 1:
        view = next(iter(found_views))
    else:
        view = "ensemble"
    if wants_dashboard(question) and not re.search(
        rf"{DEMAND}|production|filière|mix|{CARBON}|prévision|{FORECAST_SCORE}", question, re.I
    ) and view == "consommation":
        view = "ensemble"
    return list(dict.fromkeys(periods)), view


# Réduit la liste des outils proposés au LLM selon les indices détectés
# dans la question.
# Cette restriction limite les choix non pertinents et les risques
# de sélectionner un outil inadapté.
# Contrairement à explicit_call, cette fonction ne construit pas
# nécessairement les paramètres de l'appel.
def candidate_tools(question, tools):
    """Limite les choix quand le calcul demandé est explicite."""
    if SEASONAL_PEAK.search(question):
        return [tools["seasonal_peaks"]]
    if re.search(FORECAST_SCORE, question, re.I) or (
        re.search(r"précision|performance|erreur|résultats?|qualité", question, re.I)
        and re.search(r"prévision", question, re.I)
    ):
        return [tools["forecast_accuracy"]]
    periods = set(re.findall(r"\b20\d{2}(?:-\d{2})?\b", question))
    months = set(re.findall(r"\b(" + "|".join(MONTHS) + r")\b", question.lower()))
    if (len(periods) == 2 or len(months) == 2) and re.search(
        r"\bcompar\w*\b|plus (?:élevée?|faible)", question, re.I
    ):
        return [tools["compare_periods"]]
    if len(months) == 1 and len(periods) == 1:
        asks_co2 = re.search(CARBON, question, re.I)
        asks_demand = re.search(DEMAND, question, re.I)
        if asks_demand and not asks_co2:
            return [tools["consumption_monthly"]]
        if asks_co2 and not asks_demand:
            return [tools["co2_monthly"]]
    return list(tools.values())


# Essaie de déterminer directement un outil et ses paramètres
# à partir des expressions régulières et des périodes extraites.
# Si une règle correspond, l'appel MCP peut être effectué sans LLM.
# Sinon, retourne None pour permettre un éventuel recours à ReAct.
def explicit_call(question):
    """Retourne un appel complet seulement pour une demande reconnue sans ambiguïté."""
    periods = requested_periods(question)
    if SEASONAL_PEAK.search(question):
        return "seasonal_peaks", tool_args(question, "seasonal_peaks", {})
    if re.search(FORECAST_SCORE, question, re.I):
        if len(periods) == 1:
            return "forecast_accuracy", {"period": periods[0]}
        if periods == ["2022", "2024"]:
            return "forecast_accuracy", {"period": "2022-2024"}
    if re.search(r"prévision", question, re.I):
        return None
    asks_co2 = re.search(CARBON, question, re.I)
    asks_demand = re.search(DEMAND, question, re.I)
    pair_followup = re.search(FOLLOWUP, question, re.I) and re.search(r"\ble plus de\b", question, re.I)
    if len(periods) == 2 and (pair_followup or re.search(COMPARISON, question, re.I)):
        args = tool_args(question, "compare_periods", {})
        if set(args) == {"period_a", "period_b", "metric"}:
            return "compare_periods", args
    if periods and len({period[:4] for period in periods}) == 1 and bool(asks_co2) != bool(asks_demand):
        name = "co2_monthly" if asks_co2 else "consumption_monthly"
        args = {"year": int(periods[0][:4])}
        if all(len(period) == 7 for period in periods):
            args["months"] = [int(period[-2:]) for period in periods]
        return name, args
    if len(periods) == 1 and len(periods[0]) == 4 and re.search(
        MIX, question, re.I
    ):
        return "production_mix", tool_args(question, "production_mix", {})
    if len(periods) == 1 and len(periods[0]) == 4 and re.search(r"dashboard|tableau de bord", question, re.I):
        return "consumption_monthly", {"year": int(periods[0])}
    return None

# Prépare les appels MCP nécessaires à une demande de visualisation.
# Retourne une liste vide si aucun graphique n'est demandé.
def visualization_calls(question):
    """Sélectionne les calculs d'une demande graphique explicite, par période."""
    if not wants_dashboard(question):
        return []
    return period_calls(question, requested_periods(question), visual=True)

# Construit un plan d'appels MCP pour plusieurs périodes ou indicateurs.
# Cette planification est effectuée par Python, sans intervention du LLM.
def period_calls(question, periods, *, visual):
    """Construit les appels pour les périodes déjà résolues."""
    # Une plage avec « de … à … » inclut les années intermédiaires.
    range_match = re.search(r"\b(20\d{2})\s*(?:à|–|-)\s*(20\d{2})\b", question)
    if range_match and len(periods) == 2 and all(len(period) == 4 for period in periods):
        first, last = map(int, range_match.groups())
        if first <= last:
            periods = [str(year) for year in YEARS if first <= year <= last]
    single_call = explicit_call(question)
    if SEASONAL_PEAK.search(question) and periods and duration_years(question) is not None and not re.search(
        r"\b(?:19|20)\d{2}\b", question
    ):
        return [("seasonal_peaks", {"period": period}) for period in periods]
    if SEASONAL_PEAK.search(question) or (single_call and single_call[0] == "compare_periods"):
        return [single_call]
    if not periods:
        return []
    if re.search(FORECAST_SCORE, question, re.I):
        return [single_call] if single_call else [("forecast_accuracy", {"period": p}) for p in periods]
    if re.search(r"prévision", question, re.I):
        return []

    names = []
    if re.search(DEMAND, question, re.I):
        names.append("consumption_monthly")
    if re.search(CARBON, question, re.I):
        names.append("co2_monthly")
    if re.search(rf"{MIX}|\bproduction\b", question, re.I):
        names.append("production_mix")
    if not names and visual and re.search(r"tableau de bord|dashboard|électri", question, re.I):
        names = ["consumption_monthly"]

    calls = []
    for name in names:
        if name == "production_mix":
            filiere = tool_args(question, name, {}).get("filiere")
            for period in periods:
                args = {"year": int(period[:4])}
                if len(period) == 7:
                    args["month"] = int(period[-2:])
                if filiere:
                    args["filiere"] = filiere
                calls.append((name, args))
            continue
        for year in dict.fromkeys(int(period[:4]) for period in periods):
            months = [int(period[-2:]) for period in periods if period.startswith(f"{year}-")]
            args = {"year": year, **({"months": months} if months else {})}
            calls.append((name, args))
    return calls

# Fonction centrale de l'analyse.
# Ouvre une session MCP, découvre les outils, récupère les métadonnées
# du dataset et exécute les calculs demandés.
#
# Deux chemins d'exécution sont possibles :
# 1. Chemin déterministe : Python connaît déjà les outils et leurs paramètres.
# 2. Chemin agentique : le LLM intervient via ReAct lorsque les règles
#    ne permettent pas de construire les appels.
#
# Dans les deux cas, les calculs métier sont effectués par les outils MCP.
async def run_analysis(question: str) -> tuple[str, list[dict]]:
    """Décrit le périmètre et réalise les calculs MCP du tour courant."""
    steps = []
    call = explicit_call(question)
    calls = visualization_calls(question) or ([call] if call else [])
    if not wants_dashboard(question) and duration_years(question) is not None and not re.search(
        r"\b(?:19|20)\d{2}\b", question
    ):
        periods = requested_periods(question)
        if (periods and all(len(period) == 4 for period in periods)
                and re.search(DEMAND, question, re.I) and re.search(r"\bmoyenne\b", question, re.I)
                and not re.search(rf"{CARBON}|{FORECAST_SCORE}|{COMPARISON}|prévision", question, re.I)):
            calls = [("consumption_monthly", {"years": list(map(int, periods))})]
        else:
            calls = period_calls(question, periods, visual=False) or calls

    async def apply_tool_args(request, handler):
        args = tool_args(question, request.name, request.args)
        return await handler(request.override(args=args))

    try:
        async with mcp_session() as session:
            tools = {tool.name: tool for tool in await load_mcp_tools(
                session, tool_interceptors=[] if calls else [apply_tool_args]
            )}
            description = message_text(await tools.pop("describe_dataset").ainvoke({}))
            steps.append({"outil": "describe_dataset", "sortie": description, "paramètres": {}})
            if description.startswith("Erreur"):
                return description, steps
            if calls:
                # Quand la règle connaît déjà l'outil et ses paramètres, elle appelle MCP directement.
                data_steps = []
                for name, args in calls:
                    output = message_text(await tools[name].ainvoke(args))
                    data_steps.append(verified_result(name, args, output, source="règle"))
            else:
                # ReAct sollicite Llama via Ollama pour choisir parmi les outils proposés.
                graph = build_react(candidate_tools(question, tools), description)
                try:
                    result = await graph.ainvoke(
                        {"messages": [HumanMessage(content=question)]}, {"recursion_limit": 10},
                    )
                except APIError as error:
                    return f"Ollama indisponible ou modèle llama3.2 introuvable : {error}", steps
                data_steps = verified_steps(question, result["messages"])
    except Exception as error:
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        return f"Échec de l’agent ou du serveur MCP : {type(error).__name__} · {error}", steps

    if not data_steps:
        return CLARIFY_MESSAGE, steps
    steps.extend(data_steps)
    return "\n\n".join(step["sortie"] for step in data_steps), steps


# Expressions régulières décrivant le format textuel attendu
# pour les résultats de chaque outil métier.
# Elles permettent de détecter certaines sorties mal formées.
TOOL_SIGNATURES = {
    "seasonal_peaks": r"^Pointes saisonnières .*\nHiver : \d",
    "consumption_monthly": r"^Consommation moyenne, .*\n(?:\d{4}-\d{2}|Ensemble): [-+]?\d",
    "co2_monthly": r"^Taux moyen par demi-heure, .*\n\d{4}-\d{2}: [-+]?\d",
    "production_mix": r"^Production sur les demi-heures communes, .*\n.+: [-+]?\d",
    "forecast_accuracy": r"^Prévisions .*\n.+MAE.+RMSE.+Biais",
    "compare_periods": r"^(consommation|co2|production) : .*Écart .*Maximum :",
}

# Contrôle le format de la sortie, le statut d'erreur et la présence
# de valeurs non finies telles que NaN ou Infinity.
# Cette validation ne recalcule pas les indicateurs et ne constitue
# pas une preuve de leur exactitude mathématique.
def verified_result(name, args, output, *, source, error=False):
    """N’autorise que les résultats finis au format attendu ou une erreur métier."""
    if re.match(r"^[^\n]+ indisponible[s]? :", output):
        valid = False
    else:
        valid = (not error and re.search(TOOL_SIGNATURES[name], output) is not None
                 and re.search(r"\b(?:nan|inf|infinity)\b", output, re.I) is None)
        if not valid:
            # Un résultat invalide est remplacé par un message. La boucle ne relance pas le modèle.
            output = RESULT_MESSAGE
    return {"outil": name, "sortie": output, "valide": valid, "paramètres": args, "source": source}

# Produit une trace structurée contenant le nom de l'outil,
# ses paramètres, sa sortie, son statut de validation
# et l'origine de l'appel : règle Python ou ReAct.
def verified_steps(question, messages):
    """Écarte le texte du modèle, les outils inconnus et les sorties non valides."""
    turn = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        turn.append(message)
    calls = {call["id"]: call for message in turn for call in getattr(message, "tool_calls", [])}
    steps = []
    for message in reversed(turn):
        if not isinstance(message, ToolMessage):
            continue
        call = calls.get(message.tool_call_id)
        if not call or call["name"] != message.name or message.name not in TOOL_SIGNATURES:
            continue
        args = tool_args(question, message.name, call["args"])
        steps.append(verified_result(message.name, args, message_text(message),
                                     source="ReAct", error=message.status == "error"))
    return steps

# Construit le graphe ReAct utilisé lorsque les règles déterministes
# ne suffisent pas à sélectionner un outil et ses paramètres.
# ReAct (Reasoning + Acting) permet au modèle de choisir des actions
# et de demander leur exécution à travers des outils.
def build_react(tools, description=""):
    # Llama 3.2 tourne via Ollama en local. ChatOpenAI envoie les requêtes à son API compatible OpenAI.
    model = ChatOpenAI(model="llama3.2", base_url="http://localhost:11434/v1",
                       api_key="ollama-local", temperature=0, timeout=90, max_retries=0)
    # temperature = 0 : réduit la variabilité des réponses du modèle
    # timeout = 90 : configure le délai d'attente des requêtes adressées au modèle.
    # max_retries=0 : désactive les nouvelles tentatives automatiques du client LLM.
    for tool in tools:
        # Configure les outils pour permettre un retour direct de leurs résultats.
        tool.return_direct = True
        # Évite une nouvelle reformulation des résultats numériques par le LLM après l'exécution des outils.
    # Construit automatiquement le sous-graphe ReAct.
    # Le modèle reçoit les outils autorisés, leurs schémas de paramètres,
    # le system prompt et la description du dataset.
    # Son rôle est de sélectionner des actions, pas d'effectuer les calculs.
    return create_react_agent(model, tools, prompt=f"{SYSTEM_PROMPT}\n{description}")


# Nœud du workflow LangGraph chargé de lancer l'analyse
# et de mettre à jour l'état partagé à partir des résultats obtenus.
# Contrairement à run_analysis, cette fonction gère également
# le contexte conversationnel et le plan de visualisation.
async def analyse(state: AgentState):
    answer, steps = await run_analysis(state["resolved"])
    changes = {"answer": answer, "steps": steps, "render": False, "dashboard": None}
    results = [step for step in steps if "valide" in step]
    if results and all(step["valide"] for step in results):
        # On mémorise les périodes réellement utilisées, par exemple 2024-01 et 2024-07.
        periods, view = dashboard_request(state["resolved"], results)
        changes["periods"] = periods
        tool_name = results[0]["outil"]
        changes["monthly_tool"] = tool_name if len(results) == 1 and tool_name in MONTHLY_TOPICS else ""
        filieres = {step["paramètres"].get("filiere") for step in results if step["outil"] == "production_mix"}
        filiere = next(iter(filieres)) if len(filieres) == 1 and view in {"production", "co2_et_production"} else None
        changes["filiere"] = filiere if len(results) == 1 and tool_name == "production_mix" else None
        if periods:
            changes["dashboard"] = {"periods": periods, "view": view}
            if filiere:
                changes["dashboard"]["filiere"] = filiere
            changes["render"] = wants_dashboard(state["resolved"])
    return changes

# Nœud chargé de générer le dashboard à partir du plan mémorisé.
# make_dashboard est un outil local LangChain exécuté directement
# dans le processus de l'application, sans nouvel appel MCP.
# Cette séparation distingue la logique de présentation
# des services d'analyse métier exposés par MCP.
async def visualisation(state: AgentState):
    """Appelle le tool local avec le dernier plan validé, sans générer de chiffres via le LLM."""
    params = state["dashboard"]
    output = await make_dashboard.ainvoke(params)
    path = dashboard_path(output)
    summary = (output.partition("\n")[2] if path and path.is_file()
               else output if output.startswith("Dashboard indisponible")
               else "Le fichier HTML du tableau de bord est introuvable.")
    step = {"outil": "make_dashboard", "sortie": output, "paramètres": params}
    return {"answer": "\n\n".join(filter(None, (state["answer"], summary))),
            "steps": [*state["steps"], step]}


def non_analysis_reply(state: AgentState):
    return {"answer": state["reason"], "steps": []}

# Construit le graphe externe de contrôle de l'application.
# Les nœuds représentent les étapes du traitement.
# Les transitions conditionnelles déterminent l'ordre d'exécution
# en fonction de l'état partagé.
def build_workflow(checkpointer=None):
    workflow = StateGraph(AgentState)
    workflow.add_node("guard_input", guard_input)
    workflow.add_node("analyse", analyse)
    workflow.add_node("visualisation", visualisation)
    workflow.add_node("refus", non_analysis_reply)
    workflow.add_node("clarification", non_analysis_reply)
    workflow.add_edge(START, "guard_input")
    # Routage conditionnel selon la valeur state["route"].
    # périmètre       -> analyse
    # hors_périmètre  -> refus
    # ambiguë         -> clarification
    # visualisation   -> réutilisation directe d'un plan graphique mémorisé
    workflow.add_conditional_edges("guard_input", lambda state: state["route"],
                                   {"périmètre": "analyse", "hors_périmètre": "refus",
                                    "ambiguë": "clarification", "visualisation": "visualisation"})
    workflow.add_conditional_edges("analyse", lambda state: state["render"],
                                   {True: "visualisation", False: END})
    for node in ("visualisation", "refus", "clarification"):
        workflow.add_edge(node, END)
    return workflow.compile(checkpointer=checkpointer)


# Avant with_memory = build_workflow(memory) :
# Version du workflow avec mémoire conversationnelle.
# MemorySaver conserve les checkpoints associés à chaque thread_id.
with_memory = build_workflow(memory)
without_memory = build_workflow()


# Point d'entrée principal de l'agent, appelé depuis app.py.
# Reçoit la question utilisateur, l'identifiant de conversation
# et le mode de mémoire sélectionné dans Streamlit.
async def run_agent(question: str, thread_id: str, *, use_memory: bool = True):
    """Le mode sans mémoire utilise un graphe compilé sans checkpointer."""
    workflow = with_memory if use_memory else without_memory
    # Le même thread_id permet de retrouver l'état sauvegardé du même fil.
    config = {"configurable": {"thread_id": thread_id}} if use_memory else None
    result = await workflow.ainvoke({"question": question}, config)
    return result["answer"], result["steps"]
