"""Reading rental jobs' outputs on S3 (s3://bucket/prefix/<job>/results/...), for lab/rental_resume.py and
lab/judge_shards.py. Pods write these, so their paths are checked before anything is saved under them."""
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from urllib.parse import urlparse

import boto3

s3 = boto3.client("s3")


@dataclass(frozen=True)
class Output:
    bucket: str
    key: str
    size: int
    modified: datetime

    def read(self, start: int, end: int) -> bytes:
        return s3.get_object(Bucket=self.bucket, Key=self.key, Range=f"bytes={start}-{end}")["Body"].read()

    def download(self, target):
        s3.download_file(self.bucket, self.key, str(target))

    def link(self, seconds: int) -> str:
        return s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": self.key},
                                         ExpiresIn=seconds)


def outputs(job: str) -> dict[str, Output]:
    """Each object under the job's results/, by path relative to it."""
    url = urlparse(job)
    prefix = url.path.strip("/") + "/results/"
    found = {}
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=url.netloc, Prefix=prefix):
        for o in page.get("Contents", []):
            path = o["Key"].removeprefix(prefix)
            parts = PurePosixPath(path).parts
            if not parts or path.startswith("/") or any(p in ("", ".", "..") for p in path.split("/")):
                raise ValueError(f"{job} has an output outside its results folder: {o['Key']}")
            found[path] = Output(url.netloc, o["Key"], o["Size"], o["LastModified"])
    return found


def whole_safetensors(o: Output) -> bool:
    """Whether a safetensors file was uploaded whole: its header's tensors end exactly at the end of the file."""
    if o.size < 8:
        return False
    header = int.from_bytes(o.read(0, 7), "little")
    if 8 + header > o.size:
        return False
    tensors = json.loads(o.read(8, 8 + header - 1))
    end = max((t["data_offsets"][1] for name, t in tensors.items() if name != "__metadata__"), default=0)
    return 8 + header + end == o.size


def judged(o: Output) -> bool:
    """Whether an answer file has been judged: the judge adds its metric columns."""
    first_line = o.read(0, 4095).split(b"\n", 1)[0].decode()
    return {"aligned", "coherent"} <= set(first_line.split(","))
