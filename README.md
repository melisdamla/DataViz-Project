# ÉCO₂mix France

Assistant conversationnel qui interroge les données électriques nationales de RTE et affiche un tableau de bord Plotly.

## Données

Le CSV national éCO₂mix contient 514 272 lignes et 37 colonnes dans la copie utilisée. Le projet retient les données définitives de 2022 à 2024, soit 52 602 demi-heures observées. Les principales colonnes décrivent la consommation, la production par filière, le taux de CO₂ et les prévisions de consommation. La ressource est publiée sous Licence Ouverte 2.0. [Source et dictionnaire](data/SOURCE.md)

## Questions

- Comment le profil saisonnier de la consommation varie-t-il entre 2022 et 2024 ?
- Comment évoluent la production et la part des huit filières entre 2022 et 2024 ?
- Comment évolue le taux moyen de CO₂ et comment se lit-il avec le changement de mix ?
- Quel horizon de prévision donne les plus faibles erreurs de consommation ?

## Architecture

![Architecture de l’assistant](assets/architecture.png)

Le [notebook](notebooks/01_exploration.ipynb) conserve les calculs et les résultats de référence. Le [serveur FastMCP](mcp_eco2mix_server.py) expose sept outils par stdio, dont les scores de prévision et la comparaison de périodes. Pour une question dans le périmètre, Python appelle d’abord la description du jeu. Une règle sélectionne l’outil lorsqu’elle peut lire un indicateur et une période explicites. Les autres demandes admissibles passent par ReAct. Les réponses chiffrées sont reprises directement des sorties Python. Le nœud `visualisation` appelle réellement `make_dashboard` après validation des mesures. Le fichier HTML contient au moins deux graphiques adaptés à la vue et aux périodes. Streamlit affiche le HTML dans la conversation et montre l’appel, ses paramètres et son résultat dans « Appels d’outils ». Le [dashboard 2024](assets/dashboard.html) est consultable directement dans un navigateur.

### LangGraph

![Graphe de contrôle et sous-graphe ReAct](assets/langgraph_architecture.png)

Les deux topologies sont exportées depuis `get_graph().draw_mermaid()`. Le PNG est généré localement à partir des mêmes nœuds et transitions. [Mermaid du garde d’entrée](assets/langgraph_workflow.mmd) · [Mermaid du ReAct](assets/langgraph_react.mmd)

| Élément | Rôle |
|---|---|
| **State** | `question`, `route`, question résolue ou motif, périodes, indicateur mensuel ou filière du dernier calcul validé, réponse et traces. |
| **Nodes** | `guard_input` classe l’entrée. `analyse` appelle MCP, avec ReAct pour les demandes qui nécessitent une sélection par le modèle. `refus` et `clarification` donnent une réponse prédéfinie sans appeler MCP ni Ollama. |
| **Edges** | `START → guard_input`. Une transition conditionnelle choisit analyse, refus, clarification ou visualisation d’un résultat déjà validé. Après analyse, une seconde transition décide s’il faut appeler le tool local. |
| **ReAct** | `create_react_agent` conserve la boucle `agent → tools → agent`. En pratique, les outils annotés `return_direct=True` terminent le tour après le résultat des calculs. Python contrôle la réponse et peut ensuite appeler Plotly. |
| **Mémoire** | `MemorySaver` stocke le State en RAM par `thread_id`. Le garde reprend les périodes ou la filière du dernier calcul valide du même fil. Après une part du nucléaire en 2022, « Et en 2024 ? » conserve cette filière. Le mode sans mémoire utilise un graphe sans checkpointer. |

Le garde utilise des règles explicites adaptées aux questions du projet. Une année hors couverture ou un sujet extérieur déclenche un refus. Une demande portant sur un indicateur connu mais sans période, ou un suivi sans antécédent exploitable, déclenche une demande de précision. Le modèle peut encore mal sélectionner un outil ou interpréter une demande complexe. `temperature=0` réduit les variations sans garantir l’exactitude de la sélection. Les paramètres sont vérifiés dans les outils, les calculs restent en Python et le texte du modèle ne sert pas de source chiffrée. Le résultat doit être associé à un appel du tour courant, correspondre au format attendu et contenir des valeurs finies.

Pour régénérer les schémas LangGraph à partir du code, exécuter `python render_langgraph.py`.

## Installation

Utiliser Python 3.11 et installer Ollama. Placer le CSV dans `data/` si nécessaire en suivant [SOURCE.md](data/SOURCE.md).

```powershell
python -m pip install -r requirements.txt
ollama pull llama3.2
```

Si Ollama ne fonctionne pas déjà en arrière-plan, lancer `ollama serve` dans un autre terminal. Le serveur MCP est démarré par l’agent avec le même interpréteur Python.

## Lancement

```powershell
python -m streamlit run app.py
```

Dans Streamlit, **Mémoire conversationnelle** contrôle le checkpointer, tandis que l’historique de l’écran reste visible. L’appel ne transmet que la question courante, l’identifiant et le mode de mémoire. **Nouvelle conversation** efface l’écran et crée un nouvel identifiant. Un changement de mode crée aussi un nouvel identifiant.

Pour ouvrir le notebook, sélectionner le même environnement Python dans Jupyter ou dans un éditeur compatible Jupyter.

## Exemples et valeurs de référence

| Question | Résultat calculé |
|---|---|
| Quel est le taux moyen de CO₂ de mai 2024 ? | 8,81 gCO₂/kWh environ |
| Quelle filière produit le plus en 2024 ? | Nucléaire, environ 361,7 TWh et 67,3 % des huit filières |
| Affiche le dashboard électrique de 2024. | Consommation moyenne mensuelle en GW et production 2024 par filière en TWh |
| Compare la consommation moyenne de janvier et juillet 2024. | 65,27 GW contre 43,65 GW. Écart juillet moins janvier de −21,62 GW. |
| Affiche un graphique de la précision des prévisions en mai 2024. | MAE, RMSE et biais par horizon, sur les demi-heures communes. |

Pour tester la mémoire, comparer d’abord janvier et juillet 2024 sur la consommation et le CO₂, puis demander « Et lequel de ces deux mois avait la consommation la plus élevée ? » dans le même chat.

Après « Quelle est la consommation électrique moyenne en janvier 2024 ? », « Et en juillet ? » reprend la même année et le même indicateur avec la mémoire activée. La question « Les pics de consommation sont-ils différents en été et en hiver ? » compare par défaut les maxima observés sur une demi-heure en juin–août et décembre–février, sur l’ensemble 2022–2024.

Pour tester le suivi graphique, demande la consommation et le CO₂ de deux mois, puis saisis « Représente ces résultats graphiquement ». Le même fil conserve les deux mois et les deux indicateurs. Sans mémoire, le garde demande une précision.

`CO2` et `CO₂` désignent le même indicateur. Dans une demande textuelle ou graphique sans dates explicites, la durée sélectionne les années les plus récentes **du jeu de données**. « Sur deux ans » donne 2023–2024, indépendamment de la date du jour. Pour obtenir 2022–2023, indique ces années. Un mois nommé reste appliqué à chaque année, comme « janvier des deux dernières années ». Une demande de consommation moyenne sur plusieurs années complètes utilise toutes leurs demi-heures disponibles. Une durée au-delà de la couverture est signalée avant de lancer les calculs. Dans un suivi, « ces deux années » renvoie aux périodes de la conversation.

Pour régénérer le fichier HTML de démonstration, exécuter `python viz.py`.

## Vérification

```powershell
python -m unittest discover -s tests -v
```

Ces tests utilisent MCP en local pour les demandes graphiques explicites et s’exécutent sans Ollama. Ils vérifient l’export HTML, ses deux graphiques, l’affichage dans Streamlit et la trace du tool. Ils couvrent aussi l’isolation des fils, les paramètres invalides, les erreurs numériques et la séparation entre l’historique affiché et les arguments de l’agent. Le [notebook](notebooks/01_exploration.ipynb) conserve en plus les réponses et traces des essais réels avec Ollama.

Pour rejouer le corpus complet via le serveur MCP et le modèle Ollama local pour les cas ReAct :

```powershell
python tests/prompt_regression.py
```

Le dernier essai a validé **107 prompts sur 107**. Parmi eux, 75 ont utilisé une règle de sélection et 32 se sont terminés sans appel à un outil. Les **26 tests automatisés**, dont les tests Streamlit, ont aussi réussi. Les essais ReAct figurent dans les lots de généralisation ci-dessous.

Le [rapport de non-régression](tests/prompt_results.json) conserve chaque question, la réponse observée, les outils et paramètres attendus, ainsi que la trace réelle. Une réponse chiffrée doit correspondre au texte du tool et à la période attendue. Le corpus teste les formulations d’évolution, les mois de deux années différentes, les suivis de consommation et de part par filière, les demandes ambiguës et les refus géographiques. Les tests unitaires vérifient séparément quelques résultats chiffrés de référence et le rejet des résultats invalides.

### Formulations hors du corpus initial

```powershell
python tests/prompt_generalization.py
python tests/prompt_generalization.py --fresh
```

L’essai initial a réussi 7 prompts sur 24. Les échecs comprenaient des formulations non reconnues, un mauvais indicateur et des délais dépassés par Ollama. Après correction, les mêmes 24 prompts réussissent. Un second lot de 8 prompts rédigé après la correction réussit également. Trois cas sur les deux lots corrigés passent par ReAct avec Ollama.

Les fichiers de test ne sont pas chargés par l’agent et le modèle local n’a pas été réentraîné. Les corrections portent sur les concepts et les paramètres transmis aux outils. Les réponses chiffrées continuent de venir du CSV. Ces essais couvrent les formulations et les périodes publiées. Les demandes plus libres peuvent encore nécessiter une clarification ou une vérification de la trace.

[Nouvel essai des 24 formulations](tests/generalization_results.json) · [Second lot de 8 prompts](tests/generalization_fresh.json)

## Limites

Le CSV omet deux demi-heures par an au passage à l’heure d’hiver. Les calculs utilisent les mesures disponibles. Le taux moyen de CO₂ donne le même poids à chaque demi-heure. Les erreurs de prévision utilisent les instants communs aux deux prévisions et à la mesure réalisée. La mémoire de l’agent est en RAM et s’efface au redémarrage. Le modèle peut sélectionner un mauvais outil ou une mauvaise période. L’interface affiche les sorties d’outils et leurs paramètres pour faciliter la vérification.

