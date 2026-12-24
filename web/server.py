from contextlib import asynccontextmanager
import json
import os
import warnings
from pathlib import Path

import pandas as pd
import uvicorn
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

warnings.filterwarnings("ignore")

WEB_DIR = Path(__file__).resolve().parent
REPO_DIR = WEB_DIR.parent
DATASET_PATH = REPO_DIR / "data" / "healthcare-dataset-stroke-data.csv"
DATA_JSON_PATH = WEB_DIR / "data.json"

NUM_FEATURES = ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi"]
CAT_FEATURES = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]

MODELS_CACHE = {}


def load_models():
    if MODELS_CACHE or not DATASET_PATH.exists():
        return
    df = pd.read_csv(DATASET_PATH)
    X = df.drop(columns=["id", "stroke"])
    y = df["stroke"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    prep_smotenc = ColumnTransformer(
        [
            (
                "num",
                SklearnPipeline(
                    [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
                ),
                NUM_FEATURES,
            ),
            (
                "cat",
                SklearnPipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                        ),
                    ]
                ),
                CAT_FEATURES,
            ),
        ]
    )
    cat_idx = list(range(len(NUM_FEATURES), len(NUM_FEATURES) + len(CAT_FEATURES)))

    lr_pipe = ImbPipeline(
        [
            ("preprocessor", prep_smotenc),
            ("smotenc", SMOTENC(categorical_features=cat_idx, random_state=42)),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    lr_pipe.fit(X_train, y_train)

    rf_pipe = ImbPipeline(
        [
            ("preprocessor", prep_smotenc),
            ("smotenc", SMOTENC(categorical_features=cat_idx, random_state=42)),
            ("model", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ]
    )
    rf_pipe.fit(X_train, y_train)

    MODELS_CACHE["LR - SMOTENC"] = lr_pipe
    MODELS_CACHE["RF - SMOTENC"] = rf_pipe


async def health(request):
    return JSONResponse({"status": "ok", "mode": "live-python-api", "models": list(MODELS_CACHE.keys())})


async def get_data(request):
    with open(DATA_JSON_PATH, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))


async def predict(request):
    try:
        payload = await request.json()
        model_name = payload.get("model", "LR - SMOTENC")
        threshold = float(payload.get("threshold", 0.5))
        pipe = MODELS_CACHE.get(model_name, MODELS_CACHE.get("LR - SMOTENC"))
        if pipe is None:
            return JSONResponse({"error": "Model belum siap"}, status_code=503)

        row = pd.DataFrame(
            [
                {
                    "gender": str(payload.get("gender", "Male")),
                    "age": float(payload.get("age", 45)),
                    "hypertension": int(payload.get("hypertension", 0)),
                    "heart_disease": int(payload.get("heart_disease", 0)),
                    "ever_married": str(payload.get("ever_married", "Yes")),
                    "work_type": str(payload.get("work_type", "Private")),
                    "Residence_type": str(payload.get("Residence_type", "Rural")),
                    "avg_glucose_level": float(payload.get("avg_glucose_level", 100.0)),
                    "bmi": float(payload["bmi"]) if payload.get("bmi") not in (None, "") else None,
                    "smoking_status": str(payload.get("smoking_status", "never smoked")),
                }
            ]
        )
        prob = float(pipe.predict_proba(row)[0, 1])
        pred = 1 if prob >= threshold else 0
        return JSONResponse(
            {
                "model": model_name,
                "threshold": threshold,
                "probability": round(prob, 4),
                "prediction": pred,
                "engine": "Live Python scikit-learn API",
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def homepage(request):
    return FileResponse(WEB_DIR / "index.html")


@asynccontextmanager
async def lifespan(app):
    load_models()
    yield


app = Starlette(
    routes=[
        Route("/", homepage),
        Route("/api/health", health),
        Route("/api/data", get_data),
        Route("/api/predict", predict, methods=["POST"]),
        Mount("/", app=StaticFiles(directory=str(WEB_DIR), html=True), name="static"),
    ],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  Stroke Risk Analytics Web Portal — Kelompok 5 (UMB)")
    print(f"  Buka di browser: http://localhost:{port}\n")
    uvicorn.run(app, host="127.0.0.1", port=port)
