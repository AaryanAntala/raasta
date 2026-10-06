"""Start the AWS GPU job (ADR-022): a private S3 bucket, time-limited links, one g4dn.xlarge that runs
``job.py`` from its startup script, uploads its results and terminates itself (hard cap 7 h).

    uv run --with boto3 python notebooks/aws/launch.py --vistas-urls FILE --mapdistill DIR --out-state state.json

No SSH, no key pair, no IAM role: the instance only receives links. ``collect.py``-style steps (download results,
delete the bucket, check nothing is running) are in ``--finish``.
"""

from __future__ import annotations

import argparse
import json
import secrets
import tarfile
import tempfile
from pathlib import Path

import boto3

REGION = "us-east-1"
AMI_PARAM = "/aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.7-ubuntu-22.04/latest/ami-id"
HOURS_CAP = 7
LINK_SECONDS = 8 * 3600

USER_DATA = """#!/bin/bash
exec > /var/log/job.log 2>&1
export HOME=/root
mkdir -p /data/out && cd /data
( while true; do curl -s -T /var/log/job.log "{log_put}"; sleep 120; done ) &
( sleep {cap}; shutdown -h now ) &
PY=/opt/pytorch/bin/python; [ -x $PY ] || PY=python3
$PY -m pip install -q ultralytics mapbox-vector-tile
curl -sSL -o job.py "{job_get}"
curl -sSL -o vistas_urls.txt "{urls_get}"
curl -sSL -o md.tgz "{md_get}" && mkdir -p mapdistill && tar xzf md.tgz -C mapdistill && rm md.tgz
$PY job.py vistas && $PY job.py barrier
tar czf barrier_out.tgz -C out . && curl -sS -T barrier_out.tgz "{barrier_put}"
curl -s -T /var/log/job.log "{log_put}"
shutdown -h now
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vistas-urls", type=Path)
    ap.add_argument("--mapdistill", type=Path)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument(
        "--finish", action="store_true", help="download results, delete the bucket, list instances"
    )
    a = ap.parse_args()
    s3 = boto3.client("s3", region_name=REGION)
    ec2 = boto3.client("ec2", region_name=REGION)
    if a.finish:
        st = json.loads(a.state.read_text())
        for key in ("barrier_out.tgz", "log.txt"):
            try:
                s3.download_file(st["bucket"], key, str(a.state.parent / key))
                print("downloaded", key)
            except Exception as exc:
                print("not available:", key, type(exc).__name__)
        objs = s3.list_objects_v2(Bucket=st["bucket"]).get("Contents", [])
        for o in objs:
            s3.delete_object(Bucket=st["bucket"], Key=o["Key"])
        s3.delete_bucket(Bucket=st["bucket"])
        print("bucket deleted")
        res = ec2.describe_instances(
            Filters=[
                {
                    "Name": "instance-state-name",
                    "Values": ["pending", "running", "stopping", "stopped"],
                }
            ]
        )
        print(
            "instances still present:",
            [i["InstanceId"] for r in res["Reservations"] for i in r["Instances"]],
        )
        return
    bucket = f"raasta-job-{secrets.token_hex(5)}"
    s3.create_bucket(Bucket=bucket)
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            k: True
            for k in (
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            )
        },
    )
    here = Path(__file__).parent
    s3.upload_file(str(here / "job.py"), bucket, "job.py")
    s3.upload_file(str(a.vistas_urls), bucket, "vistas_urls.txt")
    with tempfile.TemporaryDirectory() as t:
        tgz = Path(t) / "md.tgz"
        with tarfile.open(tgz, "w:gz") as tf:
            for sub in ("images/train", "images/val", "labels/train", "labels/val"):
                tf.add(a.mapdistill / sub, arcname=sub)
        s3.upload_file(str(tgz), bucket, "md.tgz")

    def get(key: str) -> str:
        return s3.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=LINK_SECONDS
        )

    def put(key: str) -> str:
        return s3.generate_presigned_url(
            "put_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=LINK_SECONDS
        )

    ud = USER_DATA.format(
        log_put=put("log.txt"),
        cap=HOURS_CAP * 3600,
        job_get=get("job.py"),
        urls_get=get("vistas_urls.txt"),
        md_get=get("md.tgz"),
        barrier_put=put("barrier_out.tgz"),
    )
    ami = boto3.client("ssm", region_name=REGION).get_parameter(Name=AMI_PARAM)["Parameter"][
        "Value"
    ]
    r = ec2.run_instances(
        ImageId=ami, InstanceType="g4dn.xlarge", MinCount=1, MaxCount=1, UserData=ud,
        InstanceInitiatedShutdownBehavior="terminate",
        BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 320, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        TagSpecifications=[{"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": "raasta-job"}]}],
    )  # fmt: skip
    iid = r["Instances"][0]["InstanceId"]
    a.state.write_text(json.dumps({"bucket": bucket, "instance": iid, "ami": ami}))
    print("launched", iid, "bucket", bucket)


if __name__ == "__main__":
    main()
