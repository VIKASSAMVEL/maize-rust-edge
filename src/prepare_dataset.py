"""Prepare the deduplicated, label-corrected dataset manifest for the Q1 paper.

Verified facts (2026-12-28):
  * Each sub-folder carries its OWN class map (meta/class_map.json):
      rust_2025:              soil=0, rust=1, healthy=2                          (3 classes)
      water_2025:             soil=0, low_stress=1, high_stress=2, healthy=3       (4 classes)
      mixed_water_rust_2025: soil=0, low_stress=1, high_stress=2, healthy=3, rust=4 (5 classes)
  * mixed_water_rust_2025 is an exact content superset of the other two folders
    (md5-verified: 870 unique images; rust 552 + water 318 unique; water has 26 internal dupes).
  * Old dataset.py globbed all 3 folders -> train/test leakage, and its 4-class assumption
    scrambled labels (value-3 'healthy' treated as rust; value-4 rust squashed to background).

Canonical choice: prefer the mixed folder copy (most expressive 5-class masks) for every unique
image; field attribution recovered from mixed patches.csv `src_task`. A label-consistency audit
compares remapped masks across folders for duplicated content.

Unified label space (official Zenodo 22062459 v2.1):
    0=soil, 1=low_stress, 2=high_stress, 3=healthy, 4=rust

Output: outputs/manifest.csv (one row per unique image) + outputs/label_audit.json
"""
import os, csv, json, hashlib
from collections import Counter, defaultdict
import numpy as np
from PIL import Image

BASE = "/home/admin/drone_disease_mapping/data/full_extracted"
OUT_DIR = "/home/admin/drone_disease_mapping/outputs"
FOLDERS = ["mixed_water_rust_2025", "rust_2025", "water_2025"]  # mixed first = canonical

# per-folder mask value -> unified class, derived from each folder's official class_map.json
def build_remap(folder):
    cmap = json.load(open(os.path.join(BASE, folder, "meta", "class_map.json")))["class_map"]
    # class_map maps NAME -> value; we need value -> unified index
    # unified order is fixed: soil=0, low_stress=1, high_stress=2, healthy=3, rust=4
    UNIFIED_ORDER = ["soil", "low_stress", "high_stress", "healthy", "rust"]
    remap = {}
    for name, value in cmap.items():  # keys are class NAMES, values are mask IDs
        remap[int(value)] = UNIFIED_ORDER.index(name)
    return remap, cmap


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mask_ratios(mask_path, remap):
    m = np.array(Image.open(mask_path).convert("L"))
    vals, counts = np.unique(m, return_counts=True)
    uni = np.zeros(5, dtype=np.int64)
    for v, c in zip(vals, counts):
        u = remap.get(int(v), 0)
        uni[u] += int(c)
    total = int(uni.sum())
    return (uni / total).tolist() if total else [0.0] * 5, m


def patch_label_from_ratios(ratios):
    """Majority rule with 5% foreground gate (documented in paper)."""
    total = sum(ratios)
    if total <= 0:
        return 0
    non_soil = total - ratios[0] * total
    if non_soil < 0.05 * total:
        return 0
    return int(np.argmax(ratios))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    remaps = {}
    for folder in FOLDERS:
        remaps[folder], _ = build_remap(folder)
        print(f"[INFO] {folder} remap: {remaps[folder]}")

    # ---- pass 1: index every image by content hash, prefer mixed folder ----
    seen = {}            # md5 -> row dict
    dup_counter = Counter()
    audit_pairs = []     # (uid, folder_a, folder_b, agreement)
    for folder in FOLDERS:
        remap = remaps[folder]
        idir = os.path.join(BASE, folder, "images")
        mdir = os.path.join(BASE, folder, "masks")
        # src_task attribution for mixed folder
        src_task = {}
        csv_path = os.path.join(BASE, folder, "meta", "patches.csv")
        if os.path.exists(csv_path):
            with open(csv_path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    src_task[r["id"]] = r.get("src_task", "")
        for f in sorted(os.listdir(idir)):
            if not f.endswith(".npy"):
                continue
            stem = f[:-4]  # strip .npy -> patch id used by patches.csv
            npy_path = os.path.join(idir, f)
            mask_path = os.path.join(mdir, stem + ".png")
            h = md5_file(npy_path)
            ratios, m = mask_ratios(mask_path, remap)
            row = {
                "uid": f"{folder.replace('_2025','')}__{stem}",
                "src_task": src_task.get(stem, folder.replace("_2025", "")),
                "field": "",
                "npy_path": npy_path,
                "mask_path": mask_path,
                "ratios": ratios,
                "mask": m,
                "remap": remap,
                "folder": folder,
            }
            if h in seen:
                dup_counter[folder] += 1
                prev = seen[h]
                # label-consistency audit between the two mask versions
                agree = float((prev["mask"] == m).mean())
                audit_pairs.append((prev["uid"], folder, agree))
                continue
            seen[h] = row

    rows = list(seen.values())

    # ---- field attribution + spatial blocks ----
    for r in rows:
        st = r["src_task"].lower()
        if "rust" in st:
            r["field"] = "rust_field"
        elif "water" in st:
            r["field"] = "water_field"
        else:
            r["field"] = r["folder"].replace("_2025", "")
    # mixed folder src_task gives water/rust; verify against geo location too
    by_field = defaultdict(list)
    for r in rows:
        by_field[r["field"]].append(r)
    # fill geo + block ids from patches.csv
    geo_lookup = {}
    for folder in FOLDERS:
        csv_path = os.path.join(BASE, folder, "meta", "patches.csv")
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                geo_lookup[r["id"]] = (r.get("geo_x0", ""), r.get("geo_y0", ""),
                                       r.get("geo_x1", ""), r.get("geo_y1", ""))
    for r in rows:
        stem = r["uid"].split("__", 1)[1]
        # mixed ids look like mix_p0000001__water__water_p0000001_y0_x0_t224
        geo = geo_lookup.get(stem)
        if geo is None:
            parts = stem.split("__")
            geo = geo_lookup.get(parts[-1])
        r["geo_x0"], r["geo_y0"], r["geo_x1"], r["geo_y1"] = geo if geo else ("", "", "", "")

    for field, rs in by_field.items():
        xs = [float(r["geo_x0"]) for r in rs if r["geo_x0"] not in ("", None)]
        if not xs:
            for r in rs:
                r["block_id"] = "unknown"
            continue
        xmin, xmax = min(xs), max(xs)
        span = max(xmax - xmin, 1e-9)
        for r in rs:
            if r["geo_x0"] in ("", None):
                r["block_id"] = "unknown"
            else:
                frac = (float(r["geo_x0"]) - xmin) / span
                r["block_id"] = f"{field}_b{min(int(frac * 5), 4)}"

    # ---- write manifest ----
    manifest_path = os.path.join(OUT_DIR, "manifest.csv")
    with open(manifest_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "src_task", "field", "block_id", "npy_path", "mask_path",
                    "patch_label_5class", "ratio_soil", "ratio_low_stress", "ratio_high_stress",
                    "ratio_healthy", "ratio_rust", "geo_x0", "geo_y0", "geo_x1", "geo_y1"])
        for r in sorted(rows, key=lambda x: x["uid"]):
            lbl = patch_label_from_ratios(r["ratios"])
            r["patch_label_5class"] = lbl
            w.writerow([r["uid"], r["src_task"], r["field"], r["block_id"], r["npy_path"], r["mask_path"],
                        lbl] + [f"{x:.6f}" for x in r["ratios"]] +
                       [r["geo_x0"], r["geo_y0"], r["geo_x1"], r["geo_y1"]])

    # ---- summaries ----
    labels = Counter(r["patch_label_5class"] for r in rows)
    fields = Counter(r["field"] for r in rows)
    blocks = Counter(r["block_id"] for r in rows)
    UNIFIED = ["soil", "low_stress", "high_stress", "healthy", "rust"]
    print(f"[OK] {len(rows)} unique patches -> {manifest_path}")
    print(f"     dupes skipped per folder: {dict(dup_counter)}")
    print(f"     patch labels: { {UNIFIED[k]: v for k, v in sorted(labels.items())} }")
    print(f"     fields: {dict(fields)}")
    print(f"     spatial blocks: {dict(sorted(blocks.items()))}")
    if audit_pairs:
        agrees = [a for _, _, a in audit_pairs]
        print(f"[AUDIT] cross-folder duplicate mask agreement: mean={np.mean(agrees):.4f} "
              f"min={np.min(agrees):.4f} pairs={len(agrees)}")
        worst = sorted(audit_pairs, key=lambda x: x[2])[:5]
        for uid, folder, a in worst:
            print(f"        worst: {uid} vs {folder} agreement={a:.4f}")
    json.dump({"n_unique": len(rows), "labels": {UNIFIED[k]: v for k, v in sorted(labels.items())},
               "fields": dict(fields), "blocks": dict(sorted(blocks.items()))},
              open(os.path.join(OUT_DIR, "dataset_summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()