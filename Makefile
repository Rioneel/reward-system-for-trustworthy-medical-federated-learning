.PHONY: install demo simulate api dashboard all test clean docker

# Install dependencies
install:
	pip install -r requirements.txt

# Generate demo data
demo:
	python scripts/prepare_demo_data.py

# Run simulation
simulate:
	python scripts/run_simulation.py

# Start API server
api:
	python run.py --mode api

# Start Streamlit dashboard
dashboard:
	python run.py --mode dashboard

# Start both API + dashboard
all:
	python run.py --mode all

# Run tests
test:
	pytest tests/ -v

# Generate report from existing results
report:
	python scripts/generate_report.py

# Seed sample results (for dashboard testing)
seed:
	python scripts/seed_results.py

# Clean generated files
clean:
	rm -rf results/metrics/*.csv results/metrics/*.json
	rm -rf results/rewards/*.csv
	rm -rf results/plots/*.png
	rm -rf results/reports/*.md
	rm -rf results/logs/*.log
	rm -rf data/demo/sample_images/*.png
	rm -f data/demo/demo_metadata.csv

# Docker
docker:
	docker-compose up --build

docker-down:
	docker-compose down
