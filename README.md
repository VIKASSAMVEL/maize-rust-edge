# Onboard UAV Multispectral Maize Disease Mapping

Code and paper source for:

> **Onboard UAV multispectral disease mapping: Jetson edge inference for real-time
> maize rust and water-stress detection with geospatial stitching**
> R. Banu Prakash, V. Dhilipkumar: Department of CSE, Vel Tech Rangarajan
> Dr. Sagunthala R&D Institute of Science and Technology, Chennai, India.
> Submitted to _Computers and Electronics in Agriculture_ (Elsevier).

The paper describes a complete **onboard** pipeline: lightweight multispectral
detectors run per image-patch on a physical **Jetson Nano** (TensorRT 8.2.1),
detections are geotagged in UTM (EPSG:32636) and average-stitched into
field-level disease maps: no ground-station post-processing. The repository
contains the full training/evaluation harness, the edge-export toolchain, the
device benchmark scripts, and the manuscript source.

## Data

This repo contains **code only**: no imagery. The datasets are public:

| Dataset                                                                                                                                                             | Used for                                                     | License   |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | --------- |
| [Zenodo 22062459](https://zenodo.org/record/22062459): UAV multispectral maize rust / water stress (DJI Phantom 4 Multispectral, two fields in Turkiye, EPSG:32636) | primary dataset (870 unique patches after md5 deduplication) | CC BY 4.0 |
| [Zenodo 16743975](https://zenodo.org/record/16743975): MS-UAV500K                                                                                                   | cross-sensor domain-gap analysis (MMD / t-SNE)               | CC BY 4.0 |

Expected local layout (all scripts assume this tree; adjust the `BASE`/`OUT_DIR`
constants at the top of each script if you relocate it):

```
drone_disease_mapping/
├── data/full_extracted/     # Zenodo 22062459 extracted (6-band TIFFs)
├── outputs/                 # manifests, results JSONs, predictions, figures
└── src/                     # this repository's Python code
```

## Pipeline

```
prepare_dataset.py  ->  outputs/manifest.csv        (dedup + unified 5-class labels + geo/block metadata)
cv_harness.py       ->  outputs/results_*.json      (single-task classifier, 3 protocols)
mt_harness.py       ->  outputs/results_*.json      (multi-task: patch + aux segmentation head)
seg_harness.py      ->  outputs/results_*.json      (SpectralUNetLite patch segmentation)
crosssensor_analysis.py / cross_domain.py           (MS-UAV500K MMD / t-SNE domain gap)
stitch_map.py        ->  georeferenced field maps   (the system figure)
```

### Label space and protocols

Unified 5-class label space: `0=soil, 1=low_stress, 2=high_stress, 3=healthy,
4=rust`. Label modes: `majority5` (official), `majority4` (stress classes
merged; comparable to legacy literature), `rust_present` / `stress_present`
(operational detection tasks).

Every harness takes `--protocol {random,spatial,fieldout}`:

- `random`: random stratified k-fold (the optimistic baseline; overstates
  deployable accuracy by 40-97 percentage points in our measurements)
- `spatial`: spatial block cross-validation (blocked splits by position)
- `fieldout`: leave-one-field-out (the deployable metric; mandatory column
  per our proposal)

Example (reproduces a paper configuration):

```bash
python src/cv_harness.py --model spectralmobilenet --mode majority5 \
    --protocol fieldout --folds 5 --seeds 3 --epochs 30 --bs 32 --tag repro
```

Environment used for the paper: Python 3.10, PyTorch 2.8.0+cu128, 7×V100-32GB.

## Edge deployment (Jetson Nano)

| Script                    | Purpose                                                                                                                                                             |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/export_edge_onnx.py` | export trained models to ONNX opset 11, input `1×9×224×224` (6 bands + NDVI/GNDVI/NDRE)                                                                             |
| `src/fix_onnx_trt.py`     | graph surgery so the TensorRT 8.2 ONNX parser accepts the graphs (Conv biases rewired from Identity nodes to initializers; output verified bit-identical under ORT) |
| `src/quant_bench.py`      | INT8 dynamic-quantization reference bench                                                                                                                           |
| `bench/probe_device.sh`   | device facts (JetPack, CUDA, TensorRT, clocks, temps)                                                                                                               |
| `bench/bench_trtexec.sh`  | single-config trtexec latency sweep                                                                                                                                 |
| `bench/matrix_all.sh`     | full FP16×5 + INT8×5 + sustained matrix                                                                                                                             |
| `bench/collect_system.sh` | tegrastats capture during sustained runs                                                                                                                            |

Device used: Jetson Nano 4GB, JetPack 4.6 (L4T R32.7.1), CUDA 10.2,
TensorRT 8.2.1, MAXN power mode. All reported edge numbers are genuine
physical-hardware measurements from this device.

## Paper source

`paper/` contains `main.tex`, `refs.bib`, and `build.ps1`.

**Build note:** the bibliography step **must** use `bibtexu` (Unicode-aware),
not MiKTeX's default byte-oriented `bibtex`: the default splits multi-byte
UTF-8 first names (e.g. the Turkish "Ç") when reducing them to initials and
produces a fatal "Invalid UTF-8 byte sequence" error. `build.ps1` wraps the
correct sequence (`pdflatex → bibtexu → pdflatex → pdflatex`) and reports
fatal/overfull/undefined-citation counts. Verified: 15 pages, 0 errors,
0 overfull boxes, 0 undefined citations.

## Legacy module warning

`src/dataset.py` is the legacy loader kept only for
`src/comparative_study.py`'s standalone architecture-comparison mode. It does
a random train/test split straight off the raw release folders, and the three
release folders overlap exactly (the leakage this paper quantifies), so
numbers produced through it are not comparable to the paper's headline
results. The paper's results come from `cv_harness.py`, `mt_harness.py`, and
`seg_harness.py`, which train on the deduplicated manifest produced by
`prepare_dataset.py` under the three leakage-free protocols.

All architecture modules (`model.py`, `comparative_study.py`, `seg_models.py`,
`multitask.py`) are included; the repository is complete.

## License

- Code: MIT (see `LICENSE`).
- Data: governed by the respective dataset licenses (both CC BY 4.0).

## Citation

If you use this code, please cite the paper (BibTeX will be posted with the
accepted version). In the meantime:

```bibtex
@misc{banuprakash2027maize,
  title  = {Onboard UAV multispectral disease mapping: Jetson edge inference
            for real-time maize rust and water-stress detection with
            geospatial stitching},
  author = {Banu Prakash, R. and Dhilipkumar, V.},
  year   = {2027},
  note   = {Submitted to Computers and Electronics in Agriculture}
}
```
