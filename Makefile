.PHONY: install train eval update-branch deploy

install:
	pip install --upgrade pip
	pip install -r requirements.txt

train:
	python train.py

# Posts the metrics and confusion matrix as a comment on the commit (needs REPO_TOKEN).
eval:
	echo "## Model metrics" > report.md
	cat Results/metrics.txt >> report.md
	printf "\n## Confusion matrix\n\n![Confusion matrix](./Results/model_results.png)\n" >> report.md
	cml comment create report.md

# Commits the new model and results to the `update` branch.
update-branch:
	git config user.name "github-actions[bot]"
	git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
	git add Model Results
	git commit -m "Update model and results" || echo "No changes to commit"
	git push --force origin HEAD:update

# Uploads the app, model and metrics to a Hugging Face Space.
# Needs HF_TOKEN (write access) and HF_SPACE, e.g. your-name/drug-classification.
deploy:
	test -n "$(HF_SPACE)" || (echo "Set HF_SPACE" && exit 1)
	pip install "huggingface_hub>=0.34"
	hf upload $(HF_SPACE) ./App . --repo-type=space --commit-message="Sync app files"
	hf upload $(HF_SPACE) ./Model Model --repo-type=space --commit-message="Sync model"
	hf upload $(HF_SPACE) ./Results Metrics --repo-type=space --commit-message="Sync metrics"
