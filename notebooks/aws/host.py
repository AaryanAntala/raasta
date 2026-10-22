"""Host the public demo on one small AWS server (replaces the Hugging Face route, which needs a paid plan for Docker).

    uv run --with boto3 python notebooks/aws/host.py up        # pack, upload, start the server
    uv run --with boto3 python notebooks/aws/host.py status    # state, address, last boot log lines
    uv run --with boto3 python notebooks/aws/host.py update    # re-upload the bundle and replace the server
    uv run --with boto3 python notebooks/aws/host.py down      # terminate, release the address, delete the bucket

No SSH, no key pair, no IAM role: the server only receives a time-limited download link for the app bundle and a link to
upload its boot log. It installs the app as a systemd service and Caddy gets an HTTPS certificate for ``<ip>.sslip.io``.
Run ``raasta api pack`` and ``(cd web && npm run build)`` first; ``CDSAPI_KEY`` (rainfall of uploaded videos) is read from
``.env`` and reaches the server inside the bundle. State is kept in ``serve/host_state.json``.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import secrets
import tarfile
import tempfile
from pathlib import Path

import boto3

REGION = "us-east-1"
AMI_PARAM = "/aws/service/canonical/ubuntu/server/22.04/stable/current/amd64/hvm/ebs-gp2/ami-id"
TYPE = "m7i.xlarge"
DISK_GB = 40
STATE = Path("serve/host_state.json")
BUNDLE = [
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "src",
    "configs",
    "metrics",
    "tests/fixtures",
    "serve/data",
    "web/dist",
]

USER_DATA = """#!/bin/bash
exec > /var/log/boot.log 2>&1
set -x
export HOME=/root DEBIAN_FRONTEND=noninteractive
( while true; do curl -s -T /var/log/boot.log "{log_put}"; sleep 60; done ) &
apt-get update -y && apt-get install -y ffmpeg curl ca-certificates
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=/root/.local/bin:$PATH
useradd --create-home raasta
mkdir -p /opt/raasta && cd /opt/raasta
curl -sSL -o bundle.tgz "{bundle_get}" && tar xzf bundle.tgz && rm bundle.tgz
mv serve/data data
export UV_PYTHON_INSTALL_DIR=/opt/pythons UV_LINK_MODE=copy  # not under /root: the service user must read it
uv sync --frozen --no-dev --extra api --extra video
chown -R raasta /opt/raasta && chmod -R a+rX /opt/pythons
chown root:root /opt/raasta/raasta.env && chmod 600 /opt/raasta/raasta.env  # read by systemd only
cat > /etc/systemd/system/raasta.service <<UNIT
[Unit]
Description=Raasta API
After=network-online.target
[Service]
User=raasta
WorkingDirectory=/opt/raasta
Environment=RAASTA_DATA_DIR=/opt/raasta/data RAASTA_CONFIG_DIR=/opt/raasta/configs RAASTA_METRICS_DIR=/opt/raasta/metrics
Environment=RAASTA_STATIC_DIR=/opt/raasta/web/dist RAASTA_ENV=hosted
EnvironmentFile=/opt/raasta/raasta.env
ExecStart=/opt/raasta/.venv/bin/raasta api serve --host 127.0.0.1 --port 8000
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
curl -sSL -o /usr/local/bin/caddy "https://caddyserver.com/api/download?os=linux&arch=amd64" && chmod +x /usr/local/bin/caddy
cat > /etc/caddy.conf <<CADDY
{host} {{
  request_body {{
    max_size 2GB
  }}
  reverse_proxy 127.0.0.1:8000
}}
CADDY
cat > /etc/systemd/system/caddy.service <<UNIT
[Unit]
Description=Caddy
After=network-online.target
[Service]
Environment=HOME=/root XDG_DATA_HOME=/var/lib/caddy XDG_CONFIG_HOME=/var/lib/caddy
ExecStart=/usr/local/bin/caddy run --config /etc/caddy.conf --adapter caddyfile
Restart=always
[Install]
WantedBy=multi-user.target
UNIT
/usr/local/bin/caddy validate --config /etc/caddy.conf --adapter caddyfile 2>&1 | tail -5
systemctl daemon-reload && systemctl enable --now raasta caddy
sleep 25; curl -s http://127.0.0.1:8000/health; echo; systemctl is-active raasta caddy
journalctl -u raasta -n 25 --no-pager; journalctl -u caddy -n 25 --no-pager; file /usr/local/bin/caddy; ls -la /opt/raasta | head -20
curl -s -T /var/log/boot.log "{log_put}"
"""


def clients() -> tuple:
    return (
        boto3.client("ec2", region_name=REGION),
        boto3.client("s3", region_name=REGION),
        boto3.client("ssm", region_name=REGION),
    )


def up() -> None:
    if STATE.exists():
        raise SystemExit(f"{STATE} exists: a server may be running; use status or down")
    ec2, s3, ssm = clients()
    bucket = f"raasta-host-{secrets.token_hex(6)}"
    s3.create_bucket(Bucket=bucket)
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={k: True for k in (
        "BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets")})  # fmt: skip
    state: dict = {"bucket": bucket}
    STATE.write_text(json.dumps(state))
    pack_and_upload(s3, bucket)
    state = launch(ec2, s3, ssm, state)
    print(f"started {state['instance']}; https://{state['host']} in about 10 minutes")


def server_env() -> bytes:
    """The server's secrets, from the deployer's .env: the Copernicus token for the rainfall of uploaded videos."""
    from dotenv import load_dotenv

    load_dotenv(".env")
    key = os.environ.get("CDSAPI_KEY", "")
    if not key:
        raise SystemExit(
            "CDSAPI_KEY is not set in .env (Copernicus Climate Data Store token; see .env.example)"
        )
    url = os.environ.get("CDSAPI_URL") or "https://cds.climate.copernicus.eu/api"
    return f"CDSAPI_URL={url}\nCDSAPI_KEY={key}\n".encode()


def pack_and_upload(s3, bucket: str) -> None:
    env = server_env()
    with tempfile.TemporaryDirectory() as tmp:
        tgz = Path(tmp) / "bundle.tgz"
        print("packing the bundle ...", flush=True)
        with tarfile.open(tgz, "w:gz") as t:
            for item in BUNDLE:
                t.add(
                    item,
                    filter=lambda ti: (
                        None if ti.name.endswith((".DS_Store", "__pycache__")) else ti
                    ),
                )
            info = tarfile.TarInfo("raasta.env")  # read by systemd (EnvironmentFile), never logged
            info.size, info.mode = len(env), 0o600
            t.addfile(info, io.BytesIO(env))
        print(f"bundle {tgz.stat().st_size / 1e9:.2f} GB, uploading ...", flush=True)
        s3.upload_file(str(tgz), bucket, "bundle.tgz")


def launch(ec2, s3, ssm, state: dict) -> dict:
    """Start the server from the bundle already in the bucket; allocates the address and group the first time."""
    bucket = state["bucket"]
    get = s3.generate_presigned_url(
        "get_object", Params={"Bucket": bucket, "Key": "bundle.tgz"}, ExpiresIn=6 * 3600
    )
    put = s3.generate_presigned_url(
        "put_object", Params={"Bucket": bucket, "Key": "boot.log"}, ExpiresIn=7 * 24 * 3600
    )
    if "alloc" not in state:
        alloc = ec2.allocate_address(Domain="vpc")
        vpc = ec2.describe_vpcs(Filters=[{"Name": "isDefault", "Values": ["true"]}])["Vpcs"][0][
            "VpcId"
        ]
        sg = ec2.create_security_group(
            GroupName=f"raasta-host-{secrets.token_hex(3)}",
            Description="raasta demo web",
            VpcId=vpc,
        )["GroupId"]
        ec2.authorize_security_group_ingress(GroupId=sg, IpPermissions=[
            {"IpProtocol": "tcp", "FromPort": p, "ToPort": p, "IpRanges": [{"CidrIp": "0.0.0.0/0"}]} for p in (80, 443)])  # fmt: skip
        ip = alloc["PublicIp"]
        state |= {
            "alloc": alloc["AllocationId"],
            "ip": ip,
            "host": ip.replace(".", "-") + ".sslip.io",
            "sg": sg,
        }
        STATE.write_text(json.dumps(state))
    ami = ssm.get_parameter(Name=AMI_PARAM)["Parameter"]["Value"]
    data = USER_DATA.format(bundle_get=get, log_put=put, host=state["host"])
    inst = ec2.run_instances(
        ImageId=ami, InstanceType=TYPE, MinCount=1, MaxCount=1, SecurityGroupIds=[state["sg"]], UserData=data,
        BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": DISK_GB, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        MetadataOptions={"HttpTokens": "required"},
        TagSpecifications=[{"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": "raasta-host"}]}],
    )["Instances"][0]["InstanceId"]  # fmt: skip
    state["instance"] = inst
    STATE.write_text(json.dumps(state))
    ec2.get_waiter("instance_running").wait(InstanceIds=[inst])
    ec2.associate_address(AllocationId=state["alloc"], InstanceId=inst)
    return state


def redeploy(repack: bool = False) -> None:
    """Replace the server with a new one (new boot script, same address); ``repack`` re-uploads the app bundle first."""
    st = json.loads(STATE.read_text())
    ec2, s3, ssm = clients()
    if repack:
        pack_and_upload(s3, st["bucket"])
    if st.get("instance"):
        ec2.terminate_instances(InstanceIds=[st["instance"]])
        ec2.get_waiter("instance_terminated").wait(InstanceIds=[st["instance"]])
    s3.delete_object(Bucket=st["bucket"], Key="boot.log")
    st = launch(ec2, s3, ssm, st)
    print(f"started {st['instance']}; https://{st['host']} in about 10 minutes")


def status() -> None:
    st = json.loads(STATE.read_text())
    ec2, s3, _ = clients()
    if "instance" in st:
        s = ec2.describe_instances(InstanceIds=[st["instance"]])["Reservations"][0]["Instances"][0][
            "State"
        ]["Name"]
        print("instance", st["instance"], s)
    print("url", f"https://{st.get('host', '?')}")
    try:
        log = (
            s3.get_object(Bucket=st["bucket"], Key="boot.log")["Body"]
            .read()
            .decode(errors="replace")
        )
        print("\n".join(log.splitlines()[-12:]))
    except Exception as exc:  # no log uploaded yet
        print("no boot log yet:", type(exc).__name__)


def down() -> None:
    st = json.loads(STATE.read_text())
    ec2, _, _ = clients()
    if st.get("instance"):
        ec2.terminate_instances(InstanceIds=[st["instance"]])
        ec2.get_waiter("instance_terminated").wait(InstanceIds=[st["instance"]])
    if st.get("alloc"):
        ec2.release_address(AllocationId=st["alloc"])
    if st.get("sg"):
        ec2.delete_security_group(GroupId=st["sg"])
    b = boto3.resource("s3", region_name=REGION).Bucket(st["bucket"])
    b.objects.all().delete()
    b.delete()
    STATE.unlink()
    print("terminated, address released, bucket deleted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["up", "status", "down", "redeploy", "update"])
    {
        "up": up,
        "status": status,
        "down": down,
        "redeploy": redeploy,
        "update": lambda: redeploy(True),
    }[ap.parse_args().cmd]()
