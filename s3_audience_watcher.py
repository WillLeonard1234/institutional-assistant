#!/usr/bin/env python3
import os, json, time, pathlib, datetime
import boto3, botocore
import requests

BUCKET = "loyal-intuizi"
PREFIX = "datastreams/marketing_audience/"
LOCAL_DIR = "/home/willleonard1/rill-loyal/local_marketing_audience"
STATE_PATH = str(pathlib.Path.home() / ".loyal_audience_state.json")

SLACK_TOKEN = os.environ.get("SLACK_BOT_TOKEN")
SLACK_CHANNEL = os.environ.get("SLACK_CHANNEL_ID", "C096AFUTWC9")
SLACK_UPLOAD_URL = "https://slack.com/api/files.upload"

def load_state():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "r") as f:
            try:
                return json.load(f)
            except Exception:
                return {}
    return {}

def save_state(state):
    with open(STATE_PATH, "w") as f:
        json.dump(state, f)

def iso_to_dt(s):
    try:
        return datetime.datetime.fromisoformat(s.replace("Z","")).astimezone(datetime.timezone.utc)
    except Exception:
        return datetime.datetime.fromtimestamp(0, tz=datetime.timezone.utc)

def dt_to_iso(dt):
    return dt.astimezone(datetime.timezone.utc).isoformat().replace("+00:00","Z")

def list_new_objects(s3):
    """Return list of (key, last_modified, size) newer than last_run."""
    state = load_state()
    last_run_iso = state.get("last_run_iso", "1970-01-01T00:00:00Z")
    last_run = iso_to_dt(last_run_iso)

    paginator = s3.get_paginator("list_objects_v2")
    new_objs = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=PREFIX):
        for obj in page.get("Contents", []):
            lm = obj["LastModified"].astimezone(datetime.timezone.utc)
            if lm > last_run and obj["Key"].lower().endswith((".csv", ".parquet")):
                new_objs.append((obj["Key"], lm, obj["Size"]))

    # sort by LastModified ascending (oldest first)
    new_objs.sort(key=lambda t: t[1])
    return new_objs, last_run

def download_object(s3, key, local_dir):
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, os.path.basename(key))
    s3.download_file(BUCKET, key, local_path)
    return local_path

def post_to_slack(filepath, channel, token, comment=None):
    with open(filepath, "rb") as f:
        data = {"channels": channel}
        if comment:
            data["initial_comment"] = comment
        headers = {"Authorization": f"Bearer {token}"}
        resp = requests.post(SLACK_UPLOAD_URL, headers=headers, data=data, files={"file": f})
        try:
            j = resp.json()
        except Exception:
            j = {"ok": False, "error": f"non-json response {resp.status_code}"}
        if not j.get("ok"):
            raise RuntimeError(f"Slack upload failed: {j}")
        return j

def main():
    # Basic env validation
    for var in ("AWS_ACCESS_KEY_ID","AWS_SECRET_ACCESS_KEY","AWS_DEFAULT_REGION"):
        if not os.environ.get(var):
            raise SystemExit(f"Missing env var: {var}")
    if not SLACK_TOKEN:
        raise SystemExit("Missing env var: SLACK_BOT_TOKEN")

    s3 = boto3.client("s3", region_name=os.environ.get("AWS_DEFAULT_REGION"))

    new_objs, last_run = list_new_objects(s3)
    if not new_objs:
        print("No new audience files.")
        return

    newest_time = last_run
    for key, lm, size in new_objs:
        print(f"Found new: {key} ({size} bytes, {lm.isoformat()})")
        local_path = download_object(s3, key, LOCAL_DIR)
        print(f"Downloaded -> {local_path}")

        # Post to Slack
        comment = f"New marketing audience file from S3:\n`{key}`"
        post_to_slack(local_path, SLACK_CHANNEL, SLACK_TOKEN, comment)
        print(f"Sent to Slack channel {SLACK_CHANNEL}")

        if lm > newest_time:
            newest_time = lm

    # Update last_run
    state = load_state()
    state["last_run_iso"] = dt_to_iso(newest_time)
    save_state(state)
    print(f"Updated state: last_run_iso={state['last_run_iso']}")

if __name__ == "__main__":
    main()
