from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.email import EmailOperator
from airflow.utils.dates import days_ago
from airflow.providers.postgres.hooks.postgres import PostgresHook

import mlflow
import boto3
import torch
import os
from ultralytics import YOLO
from PIL import Image
import tempfile
import json
import logging

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------

MLFLOW_TRACKING_URI = "https://voxup-mlflow-server.hf.space/"
RUN_ID = "8234d95af303479e811b81986b8bebb4"
MODEL_NAME = "yolov8_fire.pt"
S3_BUCKET = "cicd-pipeline-demo-bucket"
S3_PREFIX = "images/"

default_args = {
    "owner": "airflow",
    "retries": 1,
}

# ------------------------------------------------------------------
# TASKS
# ------------------------------------------------------------------

def fetch_images_from_s3(**context):
    s3 = boto3.client("s3")
    tmp_dir = tempfile.mkdtemp()

    response = s3.list_objects_v2(
        Bucket=S3_BUCKET,
        Prefix=S3_PREFIX
    )

    local_files = []

    for obj in response.get("Contents", []):
        key = obj["Key"]
        if key.endswith(".jpg"):
            local_path = os.path.join(tmp_dir, os.path.basename(key))
            s3.download_file(S3_BUCKET, key, local_path)
            local_files.append(local_path)

    context["ti"].xcom_push(key="images", value=local_files)


def preprocess_images(**context):
    images = context["ti"].xcom_pull(key="images")
    processed = []

    for img_path in images:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((640, 640))
        img.save(img_path)
        processed.append(img_path)

    context["ti"].xcom_push(key="processed_images", value=processed)

log = logging.getLogger("airflow.task")

def run_yolo_inference(**context):
    import os
    import logging
    import mlflow
    from ultralytics import YOLO

    log = logging.getLogger("airflow.task")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    model_path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"runs:/{RUN_ID}/model/{MODEL_NAME}"
    )

    model = YOLO(model_path)

    images = context["ti"].xcom_pull(key="processed_images")
    predictions = []

    for img in images:
        result = model(img, conf=0.1)[0]

        # 🔥 LOGIQUE D’ALERTE CORRECTE
        fire_detected = False
        num_boxes = 0

        if result.boxes is not None and len(result.boxes) > 0:
            fire_detected = True
            num_boxes = len(result.boxes)

            for cls, conf in zip(result.boxes.cls, result.boxes.conf):
                log.info(
                    f"[{os.path.basename(img)}] DETECTED -> "
                    f"class={int(cls)}, conf={float(conf):.3f}"
                )
        else:
            log.info(f"[{os.path.basename(img)}] NO BOXES DETECTED")

        predictions.append({
            "image": os.path.basename(img),
            "fire": fire_detected,
            "num_boxes": num_boxes
        })

    context["ti"].xcom_push(key="predictions", value=predictions)



def log_predictions_mlflow(**context):
    preds = context["ti"].xcom_pull(key="predictions")

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    with mlflow.start_run(run_name="airflow_inference", nested=True):
        mlflow.log_text(json.dumps(preds, indent=2), "predictions.json")


def branch_on_fire(**context):
    preds = context["ti"].xcom_pull(key="predictions")
    fire = any(p["fire"] for p in preds)

    return "send_fire_alert" if fire else "store_predictions_neondb"


def store_predictions_neondb(**context):
    preds = context["ti"].xcom_pull(key="predictions")
    hook = PostgresHook(postgres_conn_id="neondb")

    for p in preds:
        hook.run(
            """
            INSERT INTO predictions (image_name, fire_detected)
            VALUES (%s, %s)
            """,
            parameters=(p["image"], p["fire"])
        )

# ------------------------------------------------------------------
# DAG
# ------------------------------------------------------------------

with DAG(
    dag_id="fire_detection_pipeline",
    default_args=default_args,
    start_date=days_ago(1),
    schedule_interval=None,
    catchup=False,
) as dag:

    t1 = PythonOperator(
        task_id="fetch_images_from_s3",
        python_callable=fetch_images_from_s3,
    )

    t2 = PythonOperator(
        task_id="preprocess_images",
        python_callable=preprocess_images,
    )

    t3 = PythonOperator(
        task_id="run_yolo_inference",
        python_callable=run_yolo_inference,
    )

    t4 = PythonOperator(
        task_id="log_predictions_mlflow",
        python_callable=log_predictions_mlflow,
    )

    branch = BranchPythonOperator(
        task_id="branch_on_fire",
        python_callable=branch_on_fire,
    )

    alert = EmailOperator(
        task_id="send_fire_alert",
        to="dhiello@hotmail.fr",
        subject="🔥 Fire detected",
        html_content="Fire detected in at least one image.",
    )

    store = PythonOperator(
        task_id="store_predictions_neondb",
        python_callable=store_predictions_neondb,
    )

    t1 >> t2 >> t3 >> t4 >> branch
    branch >> alert
    branch >> store
