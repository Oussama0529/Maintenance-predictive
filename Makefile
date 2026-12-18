PY ?= python
export PYTHONPATH := src

.PHONY: install data sample train app test all

install:      ## Installe les dépendances
	$(PY) -m pip install -r requirements.txt

data:         ## Télécharge les données NASA C-MAPSS
	$(PY) scripts/download_data.py

sample:       ## Génère des données synthétiques (tests / démo hors ligne)
	$(PY) scripts/make_sample_data.py data/raw 40

train:        ## Entraîne, évalue et génère les artefacts du dashboard
	$(PY) -m pdm.train
	$(PY) scripts/update_readme.py

app:          ## Lance le dashboard
	streamlit run app/streamlit_app.py

test:         ## Lance les tests
	$(PY) -m pytest -q

all: data train app
