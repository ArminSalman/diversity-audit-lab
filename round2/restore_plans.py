"""Restore only the archived CSV and JSON plans, without extracting arbitrary paths."""
from pathlib import Path
from zipfile import ZipFile
import sys
root=Path("plans")
with ZipFile(sys.argv[1]) as archive:
    for folder, files in (("coco-val2017-300",["reference.csv","pilot.csv","plan.json"]),
                          ("coco-val2017-150",["plan.json"])):
        (root/folder).mkdir(parents=True,exist_ok=True)
        for filename in files:
            (root/folder/filename).write_bytes(archive.read(f"data/plans/{folder}/{filename}"))
