# V2G 项目常用命令. 需要先创建 .venv 并安装依赖.
PY := .venv/bin/python

.PHONY: test verify demo experiments sensitivity app fetch-elaad fetch-acn clean-results

test:
	$(PY) -m pytest -q

verify:
	$(PY) -m v2g.cli verify

demo:
	$(PY) -m v2g.cli demo --vehicles 30 --days 2 --tariff gd_2026

experiments:
	$(PY) -m v2g.cli experiments --config config/experiments/demo.toml

sensitivity:
	$(PY) -m v2g.cli sensitivity --config config/experiments/demo.toml

app:
	.venv/bin/streamlit run app.py

fetch-elaad:
	$(PY) -m v2g.cli fetch-elaad

fetch-acn:
	$(PY) -m v2g.cli fetch-acn --site caltech

clean-results:
	rm -rf results reports
