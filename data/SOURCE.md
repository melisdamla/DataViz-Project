# Source des données

- Producteur et éditeur RTE, diffusion par Open Data Réseaux Énergies.
- [Fiche de la ressource](https://www.data.gouv.fr/datasets/donnees-eco2mix-nationales-consolidees-et-definitives).
- [Téléchargement direct du CSV](https://www.data.gouv.fr/fr/datasets/r/72c72414-a2d8-4dc5-b699-ff70eb6b4c4c).
- Copie initialement récupérée le 24 novembre 2026. Analyse et application ont été vérifiées sur le fichier présent dans le projet.
- [Licence Ouverte 2.0](https://www.etalab.gouv.fr/licence-ouverte-open-licence/).
- Enregistrer sous `data/eco2mix-national-cons-def.csv`. Encodage UTF-8, séparateur point-virgule.

| Colonnes | Rôle |
|---|---|
| Périmètre, Nature | France et statut de validation |
| Date, Heure, Date et Heure | Libellés locaux et instant de référence UTC ISO 8601 |
| Consommation (MW) | Puissance réalisée, pas de 30 minutes |
| Prévision J-1 (MW), Prévision J (MW) | Prévisions de la veille et du jour même, pas de 15 minutes |
| Nucléaire, Hydraulique, Eolien, Solaire, Gaz, Charbon, Fioul, Bioénergies (MW) | Puissance par filière agrégée |
| Taux de CO2 (g/kWh) | Intensité estimée de la production française |
| Pompage, échanges physiques et commerciaux, détails par technologie | Autres séries disponibles dans le CSV |

Le fichier brut inclut plusieurs statuts. Le notebook documente la sélection de la période définitive et le traitement des changements d’heure.
