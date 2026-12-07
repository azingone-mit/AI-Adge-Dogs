"""Precompute everything the local app needs, so it runs on any laptop without LightGBM or the Kaggle download.
    python -m copilot.make_bundle      (writes local_app/bundle/)"""
import json, pickle, shutil
import numpy as np, pandas as pd
from PIL import Image
from copilot.shelter import Shelter, ROOT, BREED, COLOR, STATE
from copilot import evaluate as E
from copilot.checks import check_bio
from model import DAYS, expected_days_from_exceed
from simulate import predict_exceed
from optimize import candidate_table
import actions as A

OUT = ROOT / "local_app" / "bundle"
SHELTERS = {"Penang rescuer": "cccb18b8f8b81862f9a1ebc65d651d22", **{k.split(" (")[0]: v[0] for k, v in E.CORE.items()}}
COLS = ["PetID", "Name", "Type", "Quantity", "Age", "Gender", "Breed1", "Breed2", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "VaccinatedOrd", "DewormedOrd", "SterilizedOrd", "Health", "Fee", "State",
        "PhotoAmt", "VideoAmt", "HasName", "DescWords", "Description", "PhotoAppeal"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"breed": BREED, "color": COLOR, "state": STATE}, open(OUT / "labels.json", "w"))
    shelters = {}
    for name, rid in SHELTERS.items():
        sh = Shelter.from_rescuer(rid, photo_dir=E.PHOTOS)
        k2 = sh.k0.copy(); k2["DescWords"] = np.maximum(k2.DescWords, 80)
        bio = expected_days_from_exceed(predict_exceed(sh.models, k2), DAYS)
        _, cand = candidate_table(sh.k0, sh.models, sh.costs)
        shelters[name] = {"rescuer": rid, "listings": sh.k0[COLS].replace({np.nan: None}).to_dict("records"),
                          "base_days": [round(float(x), 2) for x in sh.base_days], "bio_days": [round(float(x), 2) for x in bio],
                          "candidates": [[int(r.i), list(r.actions), int(r.pro), round(float(r.days), 2)] for r in cand.itertuples()]}
        for pid in sh.k0.PetID:
            src = E.PHOTOS / f"{pid}-1.jpg"
            if src.exists():
                im = Image.open(src).convert("RGB"); im.thumbnail((640, 640)); im.save(OUT / "photos" / f"{pid}.jpg", quality=80)
        print(name, len(sh.k0), len(cand))
    json.dump(shelters, open(OUT / "shelters.json", "w"))
    # replay runs: the saved evaluation runs, with what each listing looked like in that run
    runs = []
    for name in list(E.CORE) + list(E.STRESS):
        d = json.loads((E.OUT / "runs" / f"{E._fname(name)}.json").read_text())
        sh = E.STRESS[name]()[0] if name in E.STRESS else Shelter.from_rescuer(E.CORE[name][0])
        base = next(k for k, v in SHELTERS.items() if v == sh.k0.RescuerID.iloc[0])
        listings = {p: {"orig": sh._desc(sh._i(p)), **sh.facts(sh._i(p))} for p in d["bios"]}
        runs.append({"name": name, "kind": "real" if name in E.CORE else "stress", "shelter": base,
                     "task": d["trace"][0]["text"], "report": d["report"], "bios": d["bios"], "listings": listings,
                     "photo_reviews": d["photo_reviews"], "plan": d["plan"], "outbox": d["outbox"],
                     "events": d["events"], "meta": d["meta"]})
    json.dump(runs, open(OUT / "runs.json", "w"), ensure_ascii=False, default=str)
    print("runs", len(runs))


if __name__ == "__main__":
    main()
