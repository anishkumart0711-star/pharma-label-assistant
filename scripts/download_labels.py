"""Download official drug labels from openFDA and save the parts we need.

Uses only the Python standard library:  python scripts/download_labels.py
Writes data/labels.json. No API key is needed for this small number of requests.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

API = "https://api.fda.gov/drug/label.json"
OUTPUT = Path(__file__).resolve().parent.parent / "data" / "labels.json"
RX, OTC = "HUMAN PRESCRIPTION DRUG", "HUMAN OTC DRUG"

# Drug name: (label type, other names people may use)
DRUGS: dict[str, tuple[str, list[str]]] = {
    "acetaminophen": (OTC, ["paracetamol", "tylenol"]),
    "albuterol": (RX, ["salbutamol", "ventolin"]),
    "allopurinol": (RX, ["zyloprim"]),
    "alprazolam": (RX, ["xanax"]),
    "amiodarone": (RX, ["pacerone"]),
    "amitriptyline": (RX, ["elavil"]),
    "amlodipine": (RX, ["norvasc"]),
    "amoxicillin": (RX, ["amoxil"]),
    "apixaban": (RX, ["eliquis"]),
    "aripiprazole": (RX, ["abilify"]),
    "atenolol": (RX, ["tenormin"]),
    "atorvastatin": (RX, ["lipitor"]),
    "azithromycin": (RX, ["zithromax"]),
    "bupropion": (RX, ["wellbutrin"]),
    "carvedilol": (RX, ["coreg"]),
    "celecoxib": (RX, ["celebrex"]),
    "cetirizine": (OTC, ["zyrtec"]),
    "ciprofloxacin": (RX, ["cipro"]),
    "citalopram": (RX, ["celexa"]),
    "clopidogrel": (RX, ["plavix"]),
    "diltiazem": (RX, ["cardizem"]),
    "doxycycline": (RX, ["vibramycin"]),
    "duloxetine": (RX, ["cymbalta"]),
    "escitalopram": (RX, ["lexapro"]),
    "fluoxetine": (RX, ["prozac"]),
    "furosemide": (RX, ["lasix"]),
    "gabapentin": (RX, ["neurontin"]),
    "glipizide": (RX, ["glucotrol"]),
    "hydrochlorothiazide": (RX, ["hctz"]),
    "ibuprofen": (OTC, ["advil", "motrin"]),
    "lamotrigine": (RX, ["lamictal"]),
    "levothyroxine": (RX, ["synthroid"]),
    "lisinopril": (RX, ["zestril", "prinivil"]),
    "lithium": (RX, ["lithobid"]),
    "loratadine": (OTC, ["claritin"]),
    "losartan": (RX, ["cozaar"]),
    "metformin": (RX, ["glucophage"]),
    "methotrexate": (RX, ["trexall"]),
    "metoprolol": (RX, ["lopressor", "toprol"]),
    "montelukast": (RX, ["singulair"]),
    "naproxen": (RX, ["naprosyn"]),
    "omeprazole": (RX, ["prilosec"]),
    "ondansetron": (RX, ["zofran"]),
    "pantoprazole": (RX, ["protonix"]),
    "prednisone": (RX, ["deltasone"]),
    "pregabalin": (RX, ["lyrica"]),
    "quetiapine": (RX, ["seroquel"]),
    "rivaroxaban": (RX, ["xarelto"]),
    "rosuvastatin": (RX, ["crestor"]),
    "sertraline": (RX, ["zoloft"]),
    "sildenafil": (RX, ["viagra"]),
    "simvastatin": (RX, ["zocor"]),
    "spironolactone": (RX, ["aldactone"]),
    "tamsulosin": (RX, ["flomax"]),
    "topiramate": (RX, ["topamax"]),
    "tramadol": (RX, ["ultram"]),
    "trazodone": (RX, ["desyrel"]),
    "valsartan": (RX, ["diovan"]),
    "venlafaxine": (RX, ["effexor"]),
    "warfarin": (RX, ["coumadin", "jantoven"]),
}

# openFDA field: readable section name. Order matters for display.
SECTIONS = {
    "boxed_warning": "Boxed warning",
    "indications_and_usage": "Indications and usage",
    "purpose": "Purpose",
    "dosage_and_administration": "Dosage and administration",
    "contraindications": "Contraindications",
    "do_not_use": "Do not use",
    "warnings_and_cautions": "Warnings and precautions",
    "warnings": "Warnings",
    "precautions": "Precautions",
    "ask_doctor": "Ask a doctor before use",
    "ask_doctor_or_pharmacist": "Ask a doctor or pharmacist",
    "stop_use": "Stop use",
    "when_using": "When using this product",
    "adverse_reactions": "Adverse reactions",
    "drug_interactions": "Drug interactions",
    "pregnancy": "Pregnancy",
    "pregnancy_or_breast_feeding": "Pregnancy or breastfeeding",
    "nursing_mothers": "Nursing mothers",
    "lactation": "Lactation",
    "pediatric_use": "Pediatric use",
    "geriatric_use": "Geriatric use",
    "use_in_specific_populations": "Use in specific populations",
    "overdosage": "Overdosage",
    "keep_out_of_reach_of_children": "Keep out of reach of children",
    "mechanism_of_action": "Mechanism of action",
    "how_supplied": "How supplied",
    "storage_and_handling": "Storage and handling",
}


def fetch(drug: str, product_type: str) -> list[dict]:
    query = f'openfda.generic_name:"{drug}" AND openfda.product_type:"{product_type}"'
    url = f"{API}?{urllib.parse.urlencode({'search': query, 'limit': 50})}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return json.load(response)["results"]
        except urllib.error.HTTPError as error:
            if error.code == 404:  # openFDA uses 404 for "no matches"
                return []
            if error.code != 429 and error.code < 500 or attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    return []


def clean(parts: list[str]) -> str:
    return re.sub(r"\s+", " ", " ".join(parts)).strip()


def choose(results: list[dict], drug: str) -> dict | None:
    """Pick one label: this ingredient only, then most complete, then newest.

    Searching for "metformin" also returns combination products, whose warnings
    would be wrong for metformin alone, so they are dropped.
    """
    single = [
        r
        for r in results
        if len(r["openfda"].get("substance_name", [])) == 1
        and drug in r["openfda"]["substance_name"][0].lower()
    ]
    return max(
        single,
        key=lambda r: (sum(s in r for s in SECTIONS), r.get("effective_time", ""), r["set_id"]),
        default=None,
    )


def simplify(result: dict, drug: str) -> dict:
    info, effective = result["openfda"], result.get("effective_time", "")
    return {
        "drug": drug,
        "aliases": DRUGS[drug][1],
        "brand_name": info.get("brand_name", [""])[0],
        "manufacturer": info.get("manufacturer_name", [""])[0],
        "product_type": info["product_type"][0],
        "set_id": result["set_id"],
        "effective_date": f"{effective[:4]}-{effective[4:6]}-{effective[6:8]}",
        "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={result['set_id']}",
        "sections": {name: clean(result[key]) for key, name in SECTIONS.items() if key in result},
    }


def main() -> int:
    labels, missing = [], []
    for number, (drug, (product_type, _)) in enumerate(DRUGS.items(), 1):
        label = choose(fetch(drug, product_type), drug)
        if label:
            labels.append(simplify(label, drug))
        else:
            missing.append(drug)
        print(f"[{number}/{len(DRUGS)}] {drug}: {'ok' if label else 'NO MATCH'}")
        time.sleep(0.3)
    if not labels:
        print("No labels downloaded, so nothing was written.")
        return 1
    OUTPUT.parent.mkdir(exist_ok=True)
    payload = {
        "source": "openFDA drug labeling API (https://open.fda.gov/apis/drug/label/)",
        "downloaded": date.today().isoformat(),
        "labels": labels,
    }
    OUTPUT.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved {len(labels)} labels to {OUTPUT}")
    if missing:
        print("Not found:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
