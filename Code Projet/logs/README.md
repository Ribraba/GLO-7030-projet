# Logs ICE

Ce dossier conserve uniquement les logs ICE utiles pour la discussion du rapport.

## Organisation

- `ice/success` : runs terminés correctement avec métriques ou artefacts sauvegardés.
- `ice/capacity` : échecs dus à la mémoire GPU ou à une charge trop ambitieuse pour ICE.
- `ice/timeout` : jobs interrompus par la limite de temps ou trop longs en pratique.

## Jobs gardés

- `bge-train-17147` : fine-tuning `BGE-base` réussi sur ICE.
- `bge-ft-eval-17152` : évaluation dense fine-tunée réussie sur subset 10%.
- `eval-17122` : évaluation Mistral réussie avec les runs principaux.
- `bge-train-17145` : OOM sur `BGE-large` avec configuration initiale.
- `bge-train-17146` : OOM sur `BGE-large` malgré un allègement.
- `dense-17013` : échec du dense full corpus par manque de capacité.
- `ice-16989` : entraînement Mistral trop ambitieux en volume.
- `dense-eval-17123` : évaluation dense arrêtée par `TIME LIMIT`.
- `ice-16994` : entraînement OK, mais reranking Mistral trop long pour le job.
