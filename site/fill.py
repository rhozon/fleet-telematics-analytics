"""Fill the numbers of results/ into the page drafts and the README (placeholders in capitals).

    python site/fill.py N_TESTS REFS_JSON
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro",
         "novembro", "dezembro"]
CLASSES_PT = ["condução segura", "curva", "falando ao telefone", "digitando", "outras atividades"]


def en(x, d=0):
    return f"{x:,.{d}f}"


def pt(x, d=0):
    return en(x, d).replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=0, lang=en):
    return lang(100 * x, d) + "%"


def maps(cam, sc, anp, n_tests, refs):
    y, m, d = anp["week_end"].split("-")
    rec = list(cam["cv_recall"].items())
    common = {"TESTS": n_tests, "CAM_BLOCKS": str(cam["blocks"]), "SCANIA_CAUGHT": str(sc["caught_at_threshold"]),
              "REFS": refs}
    e = {
        "CAM_IMAGES": en(cam["images"]), "CAM_HELD": en(len(cam["export_heldout"])),
        "ANP_WEEK": f"{int(d)} {MONTHS[int(m) - 1]} {y}", "ANP_NATIONAL": en(anp["national"], 2),
        "SCANIA_T": en(sc["threshold"], 3), "SCANIA_ALERTS": en(sc["alerts_at_threshold"]),
        "SCANIA_COST": en(sc["cost_at_threshold"]), "SCANIA_BEST": en(sc["cost_best_hindsight"]),
        "SCANIA_BESTT": en(sc["threshold_best_hindsight"], 3),
        "CAM_ACC": pct(cam["cv_accuracy"]), "CAM_F1": en(cam["cv_macro_f1"], 2),
        "CAM_HACC32": pct(cam["export_heldout_accuracy_fp32"]), "CAM_HACC8": pct(cam["export_heldout_accuracy_int8"]),
        "CAM_RECALL": "; ".join(f"{c.replace('_', ' ')} {pct(v)}" for c, v in rec),
        "CAM_MAJ": pct(cam["majority_baseline"]), "CAM_SIZE32": en(cam["size_fp32_mb"], 1),
        "CAM_SIZE": en(cam["size_int8_mb"], 1), "CAM_AGREE": pct(cam["agreement_int8_fp32"]),
        "CAM_PROBE_R": pct(cam["linear_probe"]["random_folds"]), "CAM_PROBE_B": pct(cam["linear_probe"]["block_folds"]),
        "CAM_LAT32": en(cam["latency_fp32"]["median_ms"], 1), "CAM_LAT": en(cam["latency_int8"]["median_ms"], 1),
    }
    p = {
        "CAM_IMAGES": pt(cam["images"]), "CAM_HELD": pt(len(cam["export_heldout"])),
        "ANP_WEEK_PT": f"{int(d)} de {MESES[int(m) - 1]} de {y}", "ANP_NATIONAL_PT": pt(anp["national"], 2),
        "SCANIA_T_PT": pt(sc["threshold"], 3), "SCANIA_ALERTS_PT": pt(sc["alerts_at_threshold"]),
        "SCANIA_COST_PT": pt(sc["cost_at_threshold"]), "SCANIA_BEST_PT": pt(sc["cost_best_hindsight"]),
        "CAM_ACC_PT": pct(cam["cv_accuracy"], 0, pt), "CAM_F1_PT": pt(cam["cv_macro_f1"], 2),
        "CAM_HACC32_PT": pct(cam["export_heldout_accuracy_fp32"], 0, pt),
        "CAM_HACC8_PT": pct(cam["export_heldout_accuracy_int8"], 0, pt),
        "CAM_RECALL_PT": "; ".join(f"{n} {pct(v, 0, pt)}" for n, (_, v) in zip(CLASSES_PT, rec)),
        "CAM_MAJ_PT": pct(cam["majority_baseline"], 0, pt), "CAM_SIZE32_PT": pt(cam["size_fp32_mb"], 1),
        "CAM_SIZE_PT": pt(cam["size_int8_mb"], 1), "CAM_AGREE_PT": pct(cam["agreement_int8_fp32"], 0, pt),
        "CAM_PROBE_R_PT": pct(cam["linear_probe"]["random_folds"], 0, pt),
        "CAM_PROBE_B_PT": pct(cam["linear_probe"]["block_folds"], 0, pt),
        "CAM_LAT32_PT": pt(cam["latency_fp32"]["median_ms"], 1),
        "CAM_LAT_PT": pt(cam["latency_int8"]["median_ms"], 1),
    }
    return {"en": {**common, **e}, "pt": {**common, **p}}


def main():
    n_tests, refs = sys.argv[1], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    refs = "\n".join("- " + r for r in sorted(refs.values(), key=str.lower))
    cam = json.loads((R / "camera_summary.json").read_text(encoding="utf-8"))
    sc = json.loads((R / "scania_summary.json").read_text(encoding="utf-8"))
    anp = json.loads((R / "anp_diesel.json").read_text(encoding="utf-8"))
    mp_all = maps(cam, sc, anp, n_tests, refs)
    for path, lang in [(ROOT / "site" / "fleet-telematics.qmd", "en"), (ROOT / "site" / "pt-fleet-telematics.qmd", "pt"),
                       (ROOT / "README.md", "en")]:
        s = path.read_text(encoding="utf-8")
        mp = mp_all[lang]
        for k in sorted(mp, key=len, reverse=True):
            s = s.replace(k, mp[k])
        path.write_bytes(s.encode("utf-8"))
        left = [w for w in s.split() if "_" in w and w.strip("*().,;:").replace("_", "").isalnum()
                and w.strip("*().,;:").isupper()]
        print(path.name, "placeholders left:", left)


if __name__ == "__main__":
    main()
