# Bank Marketing Term Deposit Prediction (CLD 375)

A bank calls its clients to sell term deposits, and most calls fail: only about 11% of clients say yes. This project predicts, **before the call**, how likely a client is to subscribe, so the bank can call the most promising clients first.

- **Data:** the UCI Bank Marketing dataset (`bank-additional-full.csv`), 41,188 calls made by a Portuguese bank from 2008 to 2010.
- **Model:** 7 models compared, the best 3 combined by a stacking meta-classifier, with a tuned decision threshold of 0.74. Trained in a [Colab notebook](https://colab.research.google.com/drive/1boOOUaMrXwXwUP8Mc-tFlwpz8OPbHPqG?usp=sharing).
- **Deployment:** two FastAPI services in Docker on one AWS EC2 instance. A public backend API checks each request and asks a private model service for the prediction.
- **Testing:** 37 automated tests (pytest) and a Postman collection with normal requests, error cases and a model-down case.

This is the CLD 375 (Cloud Machine Learning Foundation and Data Engineering) final project, Fall 2026, at the American University of Phnom Penh. The full write-up is in the project report.

## Contents

1. [Results](#results)
2. [How a request flows](#how-a-request-flows)
3. [The machine learning part](#the-machine-learning-part)
4. [Project structure](#project-structure)
5. [Running the tests](#running-the-tests)
6. [The public API](#the-public-api-backend-port-8000)
7. [The internal model service](#the-internal-model-service-port-8001)
8. [Running both services locally](#running-both-services-locally)
9. [Docker images](#docker-images)
10. [Deploying on EC2](#deploying-on-ec2)
11. [Testing with Postman](#testing-with-postman)
12. [Troubleshooting](#troubleshooting)
13. [Known limitations](#known-limitations)
14. [Team](#team)
15. [AI usage](#ai-usage)

## Results

Scores of the final model on the test set (8,236 clients the model never saw), at the 0.74 threshold:

| F1 | Precision | Recall | ROC-AUC | Accuracy |
| --- | --- | --- | --- | --- |
| 0.531 | 0.483 | 0.591 | 0.811 | 0.883 |

In practice: of the 1,135 clients the model flags as "yes", 48% really subscribe, against 11% if the bank called at random. That is about 4 times as many subscriptions per call. The stack beats each of its three base models on F1, though only narrowly ahead of Gradient Boosting (0.530).

We judge the models on F1 rather than accuracy because the data is imbalanced: a model that always says "no" would already score 88.7% accuracy.

## How a request flows

![Architecture](docs/architecture.png)

*The path of one request (Figure 16 in the report). The IP address is the one from the session we documented; it changes every time we redeploy.*

```
Postman --POST /predict--> backend (port 8000, public)
                             |  1. validates the input (422 if invalid)
                             |  2. maps days_since_last_contact -> pdays (null -> 999)
                             |  3. adds the 5 economic values from backend/config.py
                             v
                           model-service (port 8001, private Docker network only)
                             |  4. runs the saved pipeline: cleaning + stacking model
                             |  5. applies the threshold from model/metadata.json
                             v
Postman <--prediction, probability, threshold, model version, input received--
```

## The machine learning part

Everything below happens in `notebooks/bank_marketing.ipynb`, and each step is explained in report sections 3 to 7.

| Step | What we did |
| --- | --- |
| Hidden missing values | Six text columns use `"unknown"` instead of blanks (26% of rows). Kept as its own category |
| Duplicates | Dropped 12 exact duplicate rows |
| Code values | `pdays = 999` means "never contacted", not 999 days. Replaced by a 0/1 column `previously_contacted` |
| Outliers | Kept (they are real values); `campaign` is log-transformed |
| Leakage | Dropped `duration`: the call length is only known after the call, when the answer is already known |
| Feature selection | Dropped `housing` and `loan` (no link to the target and no effect on F1), leaving **17 inputs** |
| Split | 80/20, stratified, `random_state=42`; the test set is used once, at the end |
| Models | Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting, Linear SVM, Naive Bayes, all on the same 5 cross-validation folds |
| Meta-classifier | `StackingClassifier` over Random Forest, Gradient Boosting and Logistic Regression, with a Logistic Regression on top |
| Threshold | Tuned for F1 with `TunedThresholdClassifierCV` for every candidate: 0.74 for the stack |

All cleaning steps live inside one scikit-learn pipeline, saved as `model/model.joblib`. The model service loads that same file, so a request is prepared exactly like the training data. The shared code in `bankml/` keeps the notebook and the service from drifting apart.

## Project structure

| Path | What it is |
| --- | --- |
| `notebooks/bank_marketing.ipynb` | The notebook: profiling, cleaning, feature selection, training, evaluation, saving the model |
| `bankml/` | Shared code the saved model depends on (the contact-flag step, the preprocessing pipeline, the 17 inputs). The notebook and the model service both import it |
| `model/` | `model.joblib` (the whole trained pipeline) and `metadata.json` (inputs, threshold, allowed categories, test scores, library versions) |
| `model_service/` | Internal FastAPI app that loads the model (port 8001), with its Dockerfile |
| `backend/` | Public FastAPI app that clients call (port 8000), with its Dockerfile |
| `docker-compose.yml` | Runs both containers together |
| `scripts/deploy_ec2.sh` | One-command setup on a fresh EC2 instance |
| `postman/` | The Postman collection used for testing and the demo |
| `tests/` | pytest suite for `bankml`, the model service (including the parity test) and the backend |
| `docs/` | The architecture diagram |

The dataset itself is not committed: the notebook downloads it from the UCI repository.

## Running the tests

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest
```

Expected: `37 passed`. Always use `python -m pip` and `python -m pytest`, so the commands use the
environment's own Python (on a Mac with conda installed, plain `pytest` can pick up conda's Python instead).

The ML libraries are pinned to Google Colab's exact versions (Python 3.13, scikit-learn 1.6.1, numpy 2.4.6,
pandas 2.2.3, scipy 1.16.3, joblib 1.6.0). The model is saved with these versions, and a different
scikit-learn version may fail to load it.

## The public API (backend, port 8000)

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/health` | `{"status": "ok", "backend": "ok", "model_service": "ok"}`, or 503 with `"model_service": "unreachable"` |
| POST | `/predict` | Prediction for one client (below) |

Request: all fields are required except `project`. `days_since_last_contact` is `null` for a client never
contacted before.

```json
{"project": "de-ml-final", "age": 30, "job": "student", "marital": "single",
 "education": "professional.course", "default": "no", "contact": "cellular", "month": "sep",
 "day_of_week": "tue", "campaign": 2, "days_since_last_contact": 6, "previous": 1, "poutcome": "success"}
```

Response:

```json
{"prediction": "yes", "subscribe_probability": 0.9273, "threshold": 0.74, "model_version": "v1",
 "economic_context": {"emp_var_rate": -1.1, "cons_price_idx": 94.767, "cons_conf_idx": -50.8,
                      "euribor3m": 1.028, "nr_employed": 4963.6},
 "input_received": {"...": "the validated request"}}
```

Allowed values for each text field are in `backend/schemas.py` (copied from `model/metadata.json`).

| Code | Meaning |
| --- | --- |
| 422 | Invalid input: missing or misspelled field, wrong type, value not allowed, out of range |
| 502 | The model service answered with an error |
| 503 | The model service is unreachable, still loading, or slower than 5 seconds |
| 500 | Anything unexpected (details only in the server log) |

**Economic values.** The backend always uses the last month in the dataset (Nov 2010) for the five economic
inputs. That was a low-interest-rate month in which about 45% of clients subscribed, so the API says "yes"
more often than the 11% overall average. This is expected: the economy is one of the model's strongest
signals (report sections 4.8 and 7.4).

## The internal model service (port 8001)

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/health` | `{"status": "ok", "model_loaded": true}`, or 503 if the model failed to load |
| POST | `/predict` | `{"features": {...17 columns, dataset names...}}` -> `{"probability", "prediction", "threshold", "model_version"}` |

`tests/model_service/test_parity.py` checks that the saved model gives the notebook's exact probabilities for
5 test clients (`tests/fixtures/parity_rows.json`).

## Running both services locally

**Without Docker.** From the repo root, with the virtual environment active, in two terminals:

```bash
MODEL_DIR=model uvicorn model_service.main:app --port 8001
MODEL_SERVICE_URL=http://localhost:8001 uvicorn backend.main:app --port 8000
```

Then `curl localhost:8000/health`, or point Postman's `base_url` at `http://localhost:8000`.

**With Docker.** `docker compose up -d` pulls both images from Docker Hub and starts them on your own machine, the same way as on EC2. Stop them with `docker compose down`.

## Docker images

Build from the **repo root** (the `.` at the end), so `bankml/` and `model/` are in the build context.
`--platform linux/amd64` is required when building on Apple Silicon, because EC2 is not ARM:

```bash
docker login
docker buildx build --platform linux/amd64 -f model_service/Dockerfile -t <dockerhub-user>/bank-model-service:v1 --push .
docker buildx build --platform linux/amd64 -f backend/Dockerfile -t <dockerhub-user>/bank-backend:v1 --push .
```

`docker-compose.yml` uses the images under `ponitaponlork/`. If the model files ever change, rebuild and push
the model-service image with a new tag and update the compose file.

## Deploying on EC2

We deploy in the AWS Academy **Data Engineering sandbox**, which deletes every instance when the lab session
ends. So there is no Elastic IP and no restart to survive: we launch a fresh instance each time and the script
below sets everything up in a few minutes.

Instance: Ubuntu 24.04 LTS, `t3.micro`, key pair `vockey`. Security group: SSH (22) from your own IP, TCP 8000
from anywhere. **Port 8001 stays closed.**

```bash
ssh -i labsuser.pem ubuntu@<public-ip>
curl -fsSL https://raw.githubusercontent.com/Soxavin/Cloud-ML-DE-Final-Project/main/scripts/deploy_ec2.sh | bash
```

`scripts/deploy_ec2.sh` installs Docker, downloads `docker-compose.yml`, pulls both images from Docker Hub,
starts them and waits until `/health` answers. At the end it prints the address to put in Postman's
`base_url`. If something fails it prints the container status and logs instead.

Useful commands on the server:

| Command | What it does |
| --- | --- |
| `docker compose ps` | Shows both containers and whether they are healthy |
| `docker compose logs --tail 20` | Recent requests passing through both services |
| `docker compose stop model-service` / `start model-service` | Demonstrates the 503 error handling |
| `docker compose pull && docker compose up -d` | Updates to newly pushed images |

The script runs Docker with `sudo`, so prefix the commands above with `sudo` too (for example
`sudo docker compose ps`), and run them from `~/bank-app`.

## Testing with Postman

Run the collection in this order:

1. Launch an instance and run `scripts/deploy_ec2.sh` (see above). Keep the lab session open until you are done:
   ending it deletes the instance.
2. In a browser: `http://<public-ip>:8000/health` shows both services ok.
3. Postman: import `postman/bank-marketing.postman_collection.json`, set `base_url` to the address the script printed, then run:
    - **Health**
    - **Likely yes** (expect 0.9273, "yes"), **Likely no** (0.3971, "no"), **Borderline** (0.7282, "no", just under
      the 0.74 threshold)
    - **Errors** (all 422)
    - **Model down**: run `sudo docker compose stop model-service` on EC2 (in `~/bank-app`) first (expect 503), then `start` it again
4. On EC2, in `~/bank-app`: `sudo docker compose ps` and `sudo docker compose logs --tail 20`.

## Troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'sklearn'` when running tests | The wrong Python is running (often conda's). Check `which python` points into `.venv`, and use `python -m pytest` |
| `exec format error` on EC2 | Image built for ARM on a Mac; rebuild with `--platform linux/amd64` |
| `Permission denied (publickey)` on SSH | Old `labsuser.pem`; download it again from the current lab session's Details panel |
| `/health` returns 503 right after a restart | The model service is still loading the model; wait a few seconds |
| Postman can't connect | The lab session ended and deleted the instance, or `base_url` still has an old address. Redeploy with `scripts/deploy_ec2.sh` and update `base_url` |

## Known limitations

These are known shortcuts, each with what the stronger version would be. Report section 12 covers them in more detail.

| Shortcut | Stronger version |
| --- | --- |
| The five economic inputs are fixed at November 2010 values | Fetch current figures (central bank, Eurostat) and retrain on recent data |
| The lab sandbox deletes the instance every session, so the address changes | A normal AWS account with an Elastic IP or a domain name |
| Random train/test split over 2008 to 2010 | A time-based split: train on earlier calls, test on the latest |
| Default model settings (only leaf sizes fixed) | A hyperparameter search on the best 3 models, on the same folds |
| Plain HTTP, no authentication | HTTPS (for example Nginx with a certificate) and an API key |
| Postman is the only client | A small web form for campaign staff |
| No monitoring | Log predictions, compare them with real outcomes, retrain when the model drifts |

## Team

| Member | Role | Work |
| --- | --- | --- |
| LOEUNG Soxavin | Machine learning | Notebook (cleaning, feature selection, 7 models, stacking, evaluation), `bankml/`, the model service, its tests and the parity test, the EC2 deploy script, report sections 1 to 7, 11 and 12 |
| PONLORK Ponita | Cloud | Backend API and its tests, both Docker images, `docker-compose.yml`, the EC2 deployment, the Postman collection, report sections 8 to 10 |

## AI usage

This project was built with AI assistance, which the course permits. We used Claude (Anthropic) to help compare candidate datasets, plan the architecture and write the project spec, and to draft and debug the notebook, the services, the tests and parts of the report. The team made the decisions (the dataset, F1 as the main metric, the models, the two-service design), ran the notebook and the tests ourselves, and checked every number in the report against the notebook output. Each of us can explain our own part without notes.
