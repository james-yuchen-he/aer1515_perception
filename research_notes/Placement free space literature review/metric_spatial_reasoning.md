# Metric Spatial Reasoning in VLMs: Distance / Size / Fit (Compatibility) Benchmarks

Context: the course project argues that a VLM should *ground* the target (point at free space) while LiDAR does the *metric* measurement (e.g., how many more boxes fit on a pallet). These notes collect evidence on how good VLMs are at metric quantities and at fit/compatibility judgments. Research date: 2026-11-19.

**Metric conventions differ across papers, so numbers are not comparable across benchmarks:**
- SpatialVLM and Q-Spatial count an answer as correct if it is within 0.5x–2x of ground truth (δ = max(pred/gt, gt/pred) ≤ 2).
- SpatialRGPT-Bench counts it correct within ±25%.
- MSMU-Bench (SD-VLM) uses δ ≤ 1.25.
- VSI-Bench uses Mean Relative Accuracy (MRA): the share of 10 relative-error thresholds, from <50% down to <5%, that the answer meets.

All of these tolerances are coarse compared with what is needed to count boxes on a pallet.

---

## Q1. Metric-capable VLMs (SpatialVLM, SpatialRGPT, SpatialBot, SD-VLM, MM-Spatial, Spatial-MLLM, SpaceR, VLM-3R, ...): how they get metric ability, and reported quantitative accuracy

### Takeaway
Almost every "metric" VLM learns from synthetic QA made by lifting images into 3D, using monocular metric depth or RGB-D/3D scan annotations, and then turning 3D boxes into templated distance and size questions. Even the best models get only about 35–60% of answers within loose tolerances (0.5–2x or ±25%). Direct metric distance stays the weakest category, and frontier generalists like GPT-4o can be near zero on some metric distance tasks (VSI-Bench absolute distance MRA 5.3).

### Cited Findings
**SpatialVLM** (Chen et al., Google; CVPR 2024, pp. 14455–14465 — venue confirmed via the citation in [RoboSpatial Challenge report](https://arxiv.org/pdf/2606.31645); paper [arXiv 2401.12168](https://arxiv.org/abs/2401.12168))
- Data pipeline:
  - Filters web images with CLIP, then runs region proposals, segmentation and FlexCap captions.
  - ZoeDepth metric depth plus an estimated field of view lifts pixels to metric-scale point clouds.
  - A RANSAC floor/table plane sets the coordinate frame, and DBSCAN removes outliers.
  - Distances are rounded "human-like."
  - Produces 2B VQA examples on 10M images, billed as the "first internet-scale 3D spatial reasoning dataset in metric space." — [arXiv 2401.12168 (HTML)](https://arxiv.org/html/2401.12168v1)
- Quantitative spatial VQA (Table 2), "% in range [0.5x, 2x] of GT":

  | Model | In range | Answered with a number |
  |---|---|---|
  | SpatialVLM | **37.2%** | 99.0% |
  | PaLM 2-E | 33.9% | — |
  | PaLM-E | 23.7% | — |
  | LLaVA-1.5 | 13.0% | — |
  | InstructBLIP | 7.9% | — |
  | PaLI | 5.3% | — |
  | GPT-4V | 0.0% | 1.0% (it mostly refused) |

  — [arXiv 2401.12168v1](https://arxiv.org/html/2401.12168v1)
- Qualitative (binary predicate) accuracy: SpatialVLM 75.2%, LLaVA-1.5 71.3%, GPT-4V 68.0%. — [same](https://arxiv.org/html/2401.12168v1)
- Error grows with distance. The model works best for objects about 1–10 m from the camera, which the authors attribute to ZoeDepth's training bias. — [same](https://arxiv.org/html/2401.12168v1)
- Robustness to depth noise was tested in a manipulation domain with near-GT depth. Adding Gaussian noise (σ 0–0.3) left accuracy in range at 55.8–61.1% and MSE at about 0.04–0.05 m. — [same](https://arxiv.org/html/2401.12168v1)

**SpatialRGPT** (Cheng et al., NVIDIA; NeurIPS 2024; [arXiv 2406.01584](https://arxiv.org/html/2406.01584))
- Open Spatial Dataset (OSD):
  - Built from OpenImages with GroundingDINO detection and segmentation.
  - Metric depth from Metric3Dv2, intrinsics from WildCamera, canonical orientation from PerspectiveFields.
  - Open3D fits axis-aligned 3D boxes, which feed a 3D scene graph.
  - Size: 1M images, 5M regions, 8M template QAs and 700K LLM QAs.
  - Adds a plug-in **relative-depth** connector. — [arXiv 2406.01584](https://arxiv.org/html/2406.01584)
- SpatialRGPT-Bench quantitative results. "Success" means within ±25% of GT; each entry is success rate / absolute relative error.

  | Model | Direct distance | Horizontal distance | Vertical distance | Width | Height |
  |---|---|---|---|---|---|
  | GPT-4 (text only) | 21.6 / 1.29 | 11.5 / 2.08 | 33.0 / 0.65 | 52.3 / 0.52 | 48.1 / 1.40 |
  | GPT-4V | 29.7 / 0.92 | 25.4 / 2.75 | 33.0 / 0.48 | 51.1 / 0.37 | 68.4 / 1.57 |
  | SpatialRGPT-7B (RGB only) | 35.1 / 0.35 | 59.0 / 0.27 | 53.8 / 0.27 | 51.9 / 0.31 | 54.9 / 0.63 |
  | SpatialRGPT-7B (with depth) | 41.2 / 0.33 | 65.6 / 0.25 | 51.9 / 0.27 | 49.6 / 0.31 | 57.9 / 0.61 |
  | SpatialRGPT-VILA-1.5-8B | 45.9 / 0.31 | 68.0 / 0.22 | 56.6 / 0.28 | 48.9 / 0.28 | 61.7 / 0.41 |

  — [arXiv 2406.01584](https://arxiv.org/html/2406.01584)
- Even the best model gets direct (Euclidean) distance within ±25% only **~46%** of the time. Width and height do no better than about 50–60%, and GPT-4V is similar on size. — [same](https://arxiv.org/html/2406.01584)

**SpatialBot** (Cai et al., BAAI; [arXiv 2406.13642](https://arxiv.org/html/2406.13642v7); venue: ICRA 2025 is claimed in some places but **I could not verify it**)
- Feeds RGB plus a **sensor depth** image, encoded as millimetres in 24 bits (about 1 mm to 131 m).
- The model can call a depth API for a pixel or region.
- Trained on the SpatialQA dataset and evaluated on SpatialBench. — [arXiv 2406.13642v7](https://arxiv.org/html/2406.13642v7)
- SpatialBench results:

  | Model | Depth | Position | Counting | Reaching | Size |
  |---|---|---|---|---|---|
  | SpatialBot-3B, RGB | 84.1 | — | — | — | 28.3 |
  | SpatialBot-3B, RGB-D | >99 | — | — | — | 26.7 |
  | GPT-4o, RGB | — | 70.6 | 84.5 | 51.7 | 43.3 |
  | GPT-4o, RGB-D | — | 61.8 | 85.2 | 51.7 | 40.0 |

  Giving GPT-4o the depth image did not help, and Position got worse. — [same](https://arxiv.org/html/2406.13642v7)

**SD-VLM** (Chen et al.; NeurIPS 2025 — [NeurIPS poster](https://neurips.cc/virtual/2025/poster/118216); [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1))
- MSMU dataset: about 25K images, 700K QA pairs and 2.5M numeric values, taken from high-precision 3D scans. — [HF dataset card](https://huggingface.co/datasets/cpystan/MSMU/blob/main/README.md)
- Method: sine/cosine **depth positional encoding** added to visual tokens. Depth comes from Depth-Anything-V2 when sensor depth is missing. Built on LLaVA-1.5-7B. — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)
- MSMU-Bench (δ ≤ 1.25, about 1K QAs on unseen scans):

  | Model | Average | Abs. distance | Scale (size) est. |
  |---|---|---|---|
  | SD-VLM | **56.31** (59.19 with MSMU-CoT) | 40.0 (50.0 with CoT) | 51.35 |
  | Gemini-2 | 35.17 | 12.5 | 23.94 |
  | InternVL3-78B | 33.63 | — | — |
  | GPT-4o | 32.28 | 20.0 | 3.86 |
  | Qwen2.5-VL-72B | 30.82 | 2.5 | — |
  | SpatialBot | 29.17 | — | — |
  | SpatialRGPT | 28.98 | — | — |

  — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)

**MM-Spatial / CA-VQA** (Daxberger et al., Apple; [arXiv 2503.13111](https://arxiv.org/html/2503.13111v2); venue believed to be ICCV 2025 — **not verified in this session**)
- Cubify-Anything VQA (CA-VQA) asks metric ego-distance and object-size questions, with input options of RGB only, depth, or multi-view.
- GPT-4o scores **11.7** on CA-VQA Ego-Distance. — [arXiv 2503.13111v2](https://arxiv.org/html/2503.13111v2)
- Further results are under Q4.

**Video / 3D-reconstruction-augmented MLLMs** (all evaluated on VSI-Bench, MRA metric):

| Model | Avg | Abs. distance | Room size | Obj. size | Obj. count | Source |
|---|---|---|---|---|---|---|
| VLM-3R-7B (CUT3R 3D tokens; CVPR 2026 per [CVF supplemental](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Fan_VLM-3R_Vision-Language_Models_CVPR_2026_supplemental.pdf)) | 60.9 | 49.4 | 67.1 | 69.2 | 70.2 | [arXiv 2505.20279](https://arxiv.org/html/2505.20279) |
| Spatial-MLLM-4B (as reported in the VLM-3R table; venue unverified) | 47.0 | 34.8 | 45.1 | 63.1 | 65.3 | [arXiv 2505.20279](https://arxiv.org/html/2505.20279); own paper [arXiv 2505.23747](https://arxiv.org/pdf/2505.23747) |
| Gemini-2.5 Pro | 51.5 | 34.9 | 42.8 | 64.3 | 43.8 | [arXiv 2505.20279](https://arxiv.org/html/2505.20279) |
| Qwen2.5-VL-7B | 29.2 | 10.9 | 29.2 | 35.8 | 25.2 | [same](https://arxiv.org/html/2505.20279) |

- SpaceR-7B: reported VSI-Bench averages vary by source, roughly 41.6–45.6. Per-task numbers (absolute distance 25–28, room size 30–47) are inconsistent across secondary tables, so **treat them as unverified**. — [search summary of survey tables; primary not checked](https://arxiv.org/pdf/2511.23075v1)
- SenseNova-SI (built on Qwen3-VL / InternVL3; trained on 8M spatial samples; CVPR 2026) reports **68.8%** VSI-Bench average and 43.3% MMSI. It makes no specific claim about metric-measurement ability. — [arXiv 2511.13719](https://arxiv.org/abs/2511.13719)

**Prompting alone:** SpatialPrompt (EMNLP 2024) tells the model to reason via **reference objects** of known size, and this moves Q-Spatial δ≤2 success a lot:

| Model | Q-Spatial-ScanNet, standard → SpatialPrompt | Q-Spatial++, standard → SpatialPrompt |
|---|---|---|
| Gemini 1.5 Pro | 0.59 → 53.65 (it mostly refused before) | 0.99 → 43.17 |
| GPT-4V | 28.24 → 54.9 | 18.81 → 53.47 |
| GPT-4o | 69.41 → 71.96 | 61.06 → 62.71 |

— [arXiv 2409.09788](https://arxiv.org/html/2409.09788v1), [ACL Anthology](https://aclanthology.org/2024.emnlp-main.947)

### Inferences
- Training data for metric VLMs is "depth-lifted pseudo-ground truth" (ZoeDepth, Metric3Dv2, Depth-Anything) or 3D-scan boxes (axis-aligned). Their metric ceiling is therefore bounded by monocular depth error and box coarseness. This is exactly the error the LiDAR stage in the project would remove.
- The best single-image metric accuracy is only ~40–70% within a 0.5–2x or ±25% band. That is far from the roughly ±5 cm accuracy needed to decide whether one more box fits on a pallet. Answers within 2x of truth are useless for counting.
- Refusal is a real failure mode in its own right: GPT-4V answered with a number 1% of the time, and Gemini 1.5 Pro "consistently refused" on Q-Spatial. Generalist models therefore behave very differently depending on prompting.

### Gaps
- Could not confirm the venues of SpatialBot (ICRA 2025?), Spatial-MLLM, SpaceR, SPAR, MM-Spatial (ICCV 2025?) and OmniSpatial from primary pages in this session.
- I did not find a "SpatialLLM" paper with metric distance numbers. A model named SpatialLLM appears in 3DSRBench at 44.8% overall, but that benchmark is not metric.
- SpaceR's per-task VSI-Bench numbers come from secondary tables and conflict with each other.

---

## Q2. Benchmarks: metric / size / free-space questions, best and typical scores, human baselines

### Takeaway
On benchmarks with metric questions, frontier models land around 30–60% under lenient metrics, and humans are not much better at *eyeballing* metric quantities: VSI-Bench human MRA is only 47.0 on absolute distance and 45.9 on room size. On qualitative 3D spatial-reasoning benchmarks, humans reach 93–97% and the best models 40–60%. Several benchmark ground truths (e.g., VSI-Bench) contain measurable annotation noise.

### Cited Findings
**VSI-Bench "Thinking in Space"** (Yang et al., NYU; CVPR 2025 — [CVF supplemental](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_Thinking_in_Space_CVPR_2025_supplemental.pdf); [arXiv 2412.14171](https://arxiv.org/html/2412.14171v2); [project page](https://vision-x-nyu.github.io/thinking-in-space.github.io))
- More than 5,000 QA pairs from egocentric videos of ScanNet, ScanNet++ and ARKitScenes.
- Numerical tasks are scored with MRA, averaged over θ = 0.50…0.95.
- Absolute distance is the minimum Euclidean distance between points sampled in the two objects' boxes. Room size uses an alpha-shape of the scene point cloud. — [CVPR 2025 supplemental](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yang_Thinking_in_Space_CVPR_2025_supplemental.pdf)
- Results (MRA for numerical tasks, accuracy otherwise):

  | Model | Abs. distance | Obj. size | Room size | Obj. count | Avg |
  |---|---|---|---|---|---|
  | **Human (400-Q tiny subset)** | **47.0** | **60.4** | **45.9** | **94.3** | **79.2** |
  | Frequency chance | 32.0 | 29.9 | 33.1 | 62.1 | 34.0 |
  | GPT-4o | **5.3** | 43.8 | 38.2 | 46.2 | 34.0 |
  | Gemini-1.5 Pro | 30.9 | 64.1 | 43.6 | 56.2 | 45.4 |
  | LLaVA-Video-72B | 22.8 | 57.4 | 35.3 | 48.9 | 40.9 |
  | LLaVA-OneVision-72B | 23.9 | 57.6 | 37.5 | 43.5 | 40.2 |

  Human relative-distance and relative-direction scores are about 95. — [arXiv 2412.14171v2](https://arxiv.org/html/2412.14171v2)
- Best later models: VLM-3R-7B reaches 60.9 average (absolute distance 49.4, room size 67.1), already **exceeding the human MRA on metric tasks**. SenseNova-SI reports 68.8 average. — [arXiv 2505.20279](https://arxiv.org/html/2505.20279); [arXiv 2511.13719](https://arxiv.org/abs/2511.13719)
- **Validity caveat (ReVSI, arXiv 2604.24300, 2026):**
  - VSI-Bench ground truths come from noisy reconstructions. Examples: a room listed as 24.9 m² is really 40.0 m²; a door listed at 151 cm is really >195 cm; a chair count of 23 is really 27.
  - Sparse 16–64-frame sampling makes some questions unanswerable.
  - Open-source and fine-tuned spatial models are overestimated: Qwen3-VL-8B scores 57.4 on VSI-Bench but 49.1 on ReVSI, and VLM-3R and Cambrian-S drop on some tasks. Gemini 3 Pro is roughly stable (60.5 → 60.9). — [ReVSI project page](https://3dlg-hcvc.github.io/revsi/)

**SpatialRGPT-Bench** (NeurIPS 2024) metric distance, width and height with ±25% success: best direct distance ~46%, GPT-4V ~30% (table in Q1). — [arXiv 2406.01584](https://arxiv.org/html/2406.01584)
- SD-VLM re-annotated this benchmark with Qwen-2.5-VL and reports quantitative success of GPT-4o 13.0, InternVL3-78B 23.5, SpatialRGPT 28.7 and SD-VLM 33.3. These numbers are not comparable to the original leaderboard. — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)

**Q-Spatial Bench** (Liao, Mahmood, Fidler, Acuna; EMNLP 2024)
- 271 human-annotated questions: 170 on ScanNet and 101 in Q-Spatial++ (self-captured images). Metric is δ≤2.
- GPT-4o is best with standard prompts: 69.41 / 61.06 (65.23 overall).
- Distances between objects are "particularly challenging." — [arXiv 2409.09788](https://arxiv.org/html/2409.09788v1)
- On Q-Spatial++, SD-VLM 56.2, InternVL3-78B 53.6 and GPT-4o 52.0, under SD-VLM's own re-evaluation. — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)

**MSMU-Bench** (SD-VLM, NeurIPS 2025, δ≤1.25): best 56–59%. Frontier generalists score 30–35% average and 2.5–20% on absolute distance. — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)

**CA-VQA** (MM-Spatial): GPT-4o 11.7 on ego-distance, against 47.3 for the RGB-only specialist and 74.0 for the specialist with GT depth. — [arXiv 2503.13111v2](https://arxiv.org/html/2503.13111v2)

**3DSRBench** (Ma et al.; ICCV 2025 — [ICCV poster](https://iccv.thecvf.com/virtual/2025/poster/1723); [arXiv 2412.07825](https://arxiv.org/html/2412.07825))
- 2,772 hand-annotated multiple-choice QAs covering height, location, orientation and multi-object relations. It has **no metric-value questions**.
- Results:

  | Model | Overall | Orientation |
  |---|---|---|
  | Human | 95.7 | — |
  | SpatialReasoner (best) | 60.3 | — |
  | Gemini-2.0-Flash-think | 51.1 | — |
  | InternVL2.5-8B | 50.9 | — |
  | SpatialRGPT with depth | 48.4 | — |
  | GPT-4o | 44.2 | 21.6 |
  | SpatialRGPT without depth | 32.7 | — |

  — [arXiv 2412.07825](https://arxiv.org/html/2412.07825)

**OmniSpatial** ([arXiv 2506.03135](https://arxiv.org/html/2506.03135v2); venue unverified)
- 8.4K QAs in 50 subcategories, with a 1.5K test set. Includes a **"Spatial Compatibility"** subtask: "assess whether an object fits within a specific space", e.g., luggage in an overhead bin.
- Overall: o3 56.33, Gemini-2.5-Pro 55.19, GPT-4.1 51.78, InternVL3-78B 49.33, SoFar-3B 45.14, SpatialBot-3B 35.68, random 24.98, **human 92.63**.
- Compatibility has no separate score; the parent "Motion Analysis" column reads Gemini-2.5-Pro 71.39, o3 66.18, human 96.07.
- PointGraph and SpatialCoT prompting add only about 1.6–2.9 points. — [arXiv 2506.03135v2](https://arxiv.org/html/2506.03135v2)

**MMSI-Bench** (multi-image spatial; ICLR 2026 per search listing): best proprietary model about 40% (o3, later GPT-5), best open-source about 30%, **human 97%**. This is the "largest model–human gap" among spatial benchmarks. — [arXiv 2505.23764](https://arxiv.org/abs/2505.23764)

**RoboSpatial** (CVPR 2025 Oral) and **Where2Fit** (OmniEVA) are covered in Q3.

**SPAR / SPAR-Bench** ([arXiv 2503.22976](https://arxiv.org/abs/2503.22976))
- SPAR-7M training data. SPAR-Bench covers 33 spatial tasks over single-view, multi-view and video.
- I could not extract the human or model numbers (PDF not parseable in this session).

**SAT** ([arXiv 2412.07755](https://arxiv.org/html/2412.07755v2)): 175K synthetic static and dynamic spatial QAs over 20K scenes. It evaluates on CV-Bench, BLINK, VSR and GQA-Spatial. — [arXiv 2412.07755](https://arxiv.org/abs/2412.07755v1)
- **CV-Bench 3D** covers only *ordinal* depth order and relative distance, not metric. A secondary source quotes GPT-4o at 86.7 (depth) and 81.0 (distance), **unverified against the primary**. — [MoLE arXiv 2610.01917](https://arxiv.org/pdf/2610.01917)

### Inferences
- Human metric "eyeballing" from video is poor (VSI-Bench abs-dist MRA 47, room size 46). The relevant baseline for metric measurement is therefore a *sensor*, not a human, which supports delegating measurement to LiDAR.
- Ordinal and relational benchmarks (CV-Bench 3D, 3DSRBench) can look "solved" (80%+) while metric benchmarks stay low. A model that ranks "closer/farther" correctly cannot be assumed to measure gaps.
- Ground-truth quality matters: VSI-Bench room-size and size labels are off by tens of percent in places. Fine-tuned-model "superhuman" numbers on metric tasks should be read with caution.

### Gaps
- EmbSpatial-Bench was not covered (no numbers retrieved). It is mainly relational, not metric, per prior knowledge, so not cited.
- SPAR-Bench human and model scores were not extracted.
- CV-Bench primary numbers were not verified.
- I did not find a public VSI-Bench leaderboard snapshot dated late 2026.

---

## Q3. Benchmarks for "will it fit" / "how many fit" / free-space placement, and abstention ("none fits" / "cannot tell")

### Takeaway
Fit questions exist only as **binary yes/no compatibility** (RoboSpatial, OmniSpatial's Spatial Compatibility subtask, Where2Fit's collision-judgment half) or as free-space **pointing** (RoboSpatial "context", Where2Fit generation, RefSpatial placement). I found **no benchmark that asks how many objects fit in a space (packing/count-what-fits)**. Abstention is studied only in a 2026 preprint (SpatialUncertain), which finds that VLMs rarely abstain.

### Cited Findings
**RoboSpatial** (Song, Blukis, Tremblay, Tyree, Su, Birchfield; CVPR 2025 Oral — per the reference list in [arXiv 2606.31645](https://arxiv.org/pdf/2606.31645); paper [arXiv 2411.16537](https://arxiv.org/html/2411.16537v5))
- Three question types:
  - **Configuration**: relations, yes/no.
  - **Context**: point at vacant space in a direction relative to a reference object.
  - **Compatibility**: "Can the chair be placed in front of the table?", True/False.
- **Compatibility ground truth** comes from the scene's 3D bounding boxes plus the target object's size. A virtual box of that size is placed at a candidate ground-plane location, with translation and in-plane rotation allowed. It must not intersect existing boxes and must leave ≥10 cm margin per axis. — [arXiv 2411.16537v5](https://arxiv.org/html/2411.16537v5)
- Scale: about 1M images, 5K scans, 3M QAs. RoboSpatial-Val has 6,000 Qs; the out-of-domain RoboSpatial-Home has 350 Qs. No human baseline is reported. — [same](https://arxiv.org/html/2411.16537v5)
- Compatibility accuracy on RoboSpatial-Home (binary task, so 50% is chance):

  | Model | Before → after RoboSpatial fine-tuning |
  |---|---|
  | GPT-4o (no fine-tuning) | 58.1 |
  | Molmo (no fine-tuning) | **18.1** (well below chance) |
  | VILA | 69.0 → 78.0 |
  | LLaVA-NeXT | 70.5 → 80.1 |
  | SpaceLLaVA | 41.0 → 72.4 |
  | RoboPoint | 70.5 → 81.0 |
  | 3D-LLM | 35.2 → 52.3 |
  | LEO | 38.1 → 57.1 |

  The column mapping is my reading of Table 4, flagged by the extractor as slightly ambiguous. — [same](https://arxiv.org/html/2411.16537v5)
- The in-domain RoboSpatial-Val indoor compatibility column shows the same pattern:

  | Model | Before → after fine-tuning |
  |---|---|
  | GPT-4o | 59.4 |
  | Molmo | 60.0 |
  | LEO | 58.3 → 82.5 |
  | VILA | 56.3 → 77.2 |

  — [same](https://arxiv.org/html/2411.16537v5)
- **Context (free-space pointing) is much harder out of domain.** On RoboSpatial-Home, GPT-4o scores 5.7 and Molmo 0.1. The best fine-tuned model is RoboPoint+RoboSpatial at 31.1. — [same](https://arxiv.org/html/2411.16537v5)
- The CVPR 2025 supplement notes the dataset does **not** cover containment ("fits inside/under"). — [CVPR 2025 supplemental](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Song_RoboSpatial_Teaching_Spatial_CVPR_2025_supplemental.pdf)
- **RoboSpatial Challenge, CVPR 2026 (ERA workshop) — winning entry "RoboSpatialBrain"**, built on RoboBrain2.5-8B-NV. The organizers define compatibility as "assessing whether the identified space can accommodate a target object given its metric dimensions." — [arXiv 2606.31645](https://arxiv.org/pdf/2606.31645)
  - Overall success: **80.9%** (Configuration 88.6, Compatibility 83.8, Context 70.5).
  - Compatibility rose from **40.0 → 83.8** purely by forcing a `<think>` prefix and adding a reasoning post-prompt. The base model was below chance on a binary task.
  - Fine-tuning on 24K EmbodiedScan compatibility QAs helped without prompting (40.0 → 67.6), but *hurt* with the best prompting (83.8 → 71.4 → 61.0).
  - Mixed-task fine-tuning collapsed: every compatibility answer became "yes" and every configuration answer "no".
  - Fixing camera-centric vs object-centric reference-frame ambiguity added 1.7–3.3 points on context.

**Where2Fit** (in OmniEVA, Huawei Noah's Ark; [arXiv 2509.09332](https://arxiv.org/html/2509.09332v3); ICLR 2026 per a third-party wiki, **unverified**)
- 464 samples of real tables (offices, pantries, ...) at varying clutter levels:
  - 200 *generation* items: predict 2D points of free space.
  - 264 *judgment* items: would a given point collide?
- Constraints include object dimensions and fit. Example prompt: "Locate some free space for me on the table." — [arXiv 2509.09332v3 App. E.3.2](https://arxiv.org/html/2509.09332v3)
- Scores (metric not stated in the appendix):

  | Model | Where2Fit |
  |---|---|
  | OmniEVA-Base | 78.14 |
  | LLaVA-OneVision-7B | 63.32 |
  | RoboBrain-2.0-32B | 59.23 |
  | RoboPoint | 56.64 |
  | Gemini-2.5-Pro | 41.82 |
  | Qwen2.5-VL-72B | 41.49 |
  | GPT-4o | 37.15 |
  | InternVL3-8B | 33.07 |

  — [same](https://arxiv.org/html/2509.09332v3)

**OmniSpatial "Spatial Compatibility"**: whether an object fits in a space. It is multiple choice, with no separate score reported (see Q2). — [arXiv 2506.03135v2](https://arxiv.org/html/2506.03135v2)

**RefSpatial-Bench** (RoboRefer; NeurIPS 2025)
- About 200 real images with location and **placement** tasks, scored by whether the predicted point falls inside a GT mask. Multi-step reasoning chains are included; the step count varies by version.
- RoboRefer-RFT beats Gemini-2.5-Pro by 17.4 points on average. — [arXiv 2506.04308](https://arxiv.org/html/2506.04308v4); [HF card](https://huggingface.co/datasets/BAAI/RefSpatial-Bench/blob/refs%2Fpr%2F2/README.md)

**BOP-Ask** (NVIDIA; CVPR 2026)
- 33M QAs from about 150K BOP images, with pixel-level answers. Covers pose, grasp affordance, motion planning, object relations and depth relations.
- I found no explicit "fit" task. — [CVF open access](https://openaccess.thecvf.com/content/CVPR2026/html/Bhat_BOP-ASK_Object-Interaction_Reasoning_for_Vision-Language_Models_CVPR_2026_paper.html); [arXiv 2511.16857](https://arxiv.org/html/2511.16857v2)

**"How many fit" / packing:** An extended search found no VLM benchmark for bin packing or counting how many objects fit. The closest work is counting benchmarks, where accuracy falls monotonically as object count rises (e.g., VLMCountBench). — [arXiv 2510.04401](https://arxiv.org/html/2510.04401); [arXiv 2511.17722](https://arxiv.org/html/2511.17722)

**Abstention**
- **SpatialUncertain**, "Seeing Isn't Knowing: Do VLMs Know When Not to Answer Spatial Questions?" (arXiv 2605.30557, May 2026, revised Oct 2026; preprint):
  - Uses controlled 3D-simulated occlusion and perspective-ambiguity conditions where "Cannot Determine" is the right answer. Eight VLMs were tested.
  - Models do not become more cautious as evidence disappears.
  - Under perspective conflict they follow the projected 2D appearance; the true 3D relation is "barely decodable" from their internals.
  - Prompting and fine-tuning do not fix this.
  - "Providing a better viewpoint is substantially more effective than adding depth information." — [arXiv 2605.30557](https://arxiv.org/abs/2605.30557); [project page](https://zhangyuejoslin.github.io/spatialuncertain/)
- Refusal happens implicitly in metric benchmarks but is scored as failure rather than calibrated abstention: GPT-4V output a number on only 1% of SpatialVLM questions, and Gemini 1.5 Pro "consistently refus[ed]" on Q-Spatial. — [arXiv 2401.12168](https://arxiv.org/html/2401.12168v1); [arXiv 2409.09788](https://arxiv.org/html/2409.09788v1)

### Inferences
- The project's "how many *more* boxes fit on the pallet" question appears **unaddressed by any existing benchmark**. It is a defensible novelty claim, though it rests on a negative search result, so phrase it as "to our knowledge."
- Binary compatibility accuracy is highly sensitive to prompting and yes/no bias: 18–40% (below chance) up to 84% for the same task. A pipeline that computes fit geometrically from LiDAR removes this failure mode entirely. The VLM only needs to localize the target region, which RoboSpatial "context" results show is itself still weak out of domain (≤31% for fine-tuned models, ~6% for GPT-4o).
- RoboSpatial's own compatibility labels are produced by an *explicit geometric box-placement test* (3D boxes, target dimensions, 10 cm margin). In other words, the benchmark designers used the same "measure geometrically" approach the project proposes, and the VLM is trained to imitate it.
- No benchmark scores "none fits" or "cannot tell" for fit questions. If the project includes a "no box fits" or "insufficient view" output, it would need its own evaluation protocol, e.g., abstention precision/recall in the style of SpatialUncertain.

### Gaps
- The Where2Fit metric definition and the OmniEVA venue were not confirmed from primary sources.
- OmniSpatial's Spatial Compatibility subtask has no isolated score.
- SpatialUncertain sample counts and abstention rates were not retrieved (only the abstract was read).
- I did not verify whether any 2026 benchmark beyond these (e.g., RoboSpatial-v2, EmbodiedBench variants) adds a counting-what-fits task.

---

## Q4. Does adding depth / 3D input (depth maps, point clouds, 3D reconstruction tokens) improve metric accuracy over RGB-only?

### Takeaway
Yes for metric distance, when the depth is **accurate**:
- Sensor or GT depth gives large gains (+27 points ego-distance in MM-Spatial; SpatialBot depth readout from 84 to >99%).
- Estimated depth gives moderate gains (+6 SpatialRGPT direct distance, about +9 SD-VLM, +3 VLM-3R average).

But the gain depends on *how* depth is injected (naïve depth-as-image can halve accuracy). Monocular depth can even regress results, and frontier generalists given a raw depth image do not benefit. For qualitative or viewpoint-ambiguous questions, depth helps little.

### Cited Findings
**MM-Spatial (CA-VQA), the largest documented effect:**
- Specialist MM-Spatial-3B ego-distance: **47.3 RGB-only → 74.0 with GT depth** via tool use. Object size: 24.3 → 27.4.
- **Monocular** DepthPro depth via tool use *regressed* ego-distance to 42.1.
- Generalist variant: 40.0 → 65.8 with multi-view plus GT depth.
- On SpatialRGPT-Bench, monocular-depth tool use lifted direct distance from 33.1 to 47.3. — [arXiv 2503.13111v2](https://arxiv.org/html/2503.13111v2)

**SpatialRGPT**, relative-depth plug-in vs RGB-only:
- Direct distance 35.1 → 41.2, horizontal 59.0 → 65.6.
- Vertical distance and width slightly *decreased* (53.8 → 51.9; 51.9 → 49.6). — [arXiv 2406.01584](https://arxiv.org/html/2406.01584)
- On 3DSRBench (qualitative), SpatialRGPT with depth scores 48.4 vs 32.7 without. — [arXiv 2412.07825](https://arxiv.org/html/2412.07825)

**SD-VLM**, MSMU-Bench ablation:

| Setting | MSMU-Bench success |
|---|---|
| No depth | 46.73 |
| Depth as image | **22.64** |
| Depth as tokens | 35.72 |
| Depth as text prompt | 48.78 |
| Depth positional encoding, estimated depth | 55.35 |
| Depth positional encoding, sin-cos (final) | 56.31 |
| GT depth for both training and testing | 57.71 |

Estimated depth recovers most of the gain from GT depth. — [arXiv 2509.17664](https://arxiv.org/html/2509.17664v1)

**SpatialBot**, sensor depth:
- Depth-value readout: 84.1 (RGB) → >99 (RGB-D). For the Bunny-3B baseline, 70.6 → 85.8.
- No gain on size (28.3 → 26.7).
- **GPT-4o given an RGB-D image did not improve** (size 43.3 → 40.0; position 70.6 → 61.8). — [arXiv 2406.13642v7](https://arxiv.org/html/2406.13642v7)

**VLM-3R** (CUT3R reconstruction tokens): about +3.2 VSI-Bench average over the same backbone fine-tuned without 3D tokens (57.74 → 60.90). Explicit point-cloud fusion (57.87) did no better than 2D fusion (58.12). There is no per-task breakdown. The paper's claimed absolute-distance jump of 20.2 → 49.4 is against a baseline row I could not match, so it is **unverified**. — [arXiv 2505.20279](https://arxiv.org/html/2505.20279)

**RoboSpatial**: 3D VLMs (3D-LLM, LEO) tend to beat 2D VLMs in-domain. The authors call the comparison "not entirely fair" (pretraining overlap with ScanNet/Matterport) and "inconclusive." Out of domain (RoboSpatial-Home), 3D models were *worse* on compatibility (LEO+RS 57.1 vs RoboPoint+RS 81.0). — [arXiv 2411.16537v5](https://arxiv.org/html/2411.16537v5)

**OmniEVA**: hard-coded 3D (depth→3D positional encoding) raised 3D-QA benchmark averages from 42.9 to 57.3, and gated 3D reached 58.7. No 3D-vs-2D ablation is reported for Where2Fit. Its gate fires most on "shape" prompts (76.9%) and least on state prompts (6.3%). — [arXiv 2509.09332v3](https://arxiv.org/html/2509.09332v3)

**SpatialUncertain**: for viewpoint-ambiguous or occluded relations, adding depth to the same misleading view is far less effective than a better viewpoint. — [arXiv 2605.30557](https://arxiv.org/abs/2605.30557)

**SpatialVLM**: training on depth-lifted data with simulated depth noise (σ up to 0.3) did not hurt the [0.5x, 2x] accuracy, which stayed at about 56–61%. — [arXiv 2401.12168v1](https://arxiv.org/html/2401.12168v1)

### Inferences
- The strongest evidence (MM-Spatial: +27 points with GT depth, while monocular depth regressed) says that **metric-grade depth is the key ingredient**, more than model architecture. This supports using LiDAR rather than a VLM-internal estimate.
- Even with GT depth, VLM-internal metric answers top out around 58–74% under loose tolerances (δ≤1.25 or task-specific thresholds). Explicit geometric computation on the LiDAR point cloud (e.g., free-area or box-fit arithmetic) should therefore be more reliable than feeding depth into the VLM and asking it for a number.
- How depth is fed in matters a lot (depth-as-image 22.6 vs depth positional encoding 56.3). "Just give the VLM a depth map" is not a safe baseline. A fair RGB-D VLM baseline in the project should use a model trained to consume depth (SpatialRGPT, SpatialBot, SD-VLM) or a tool-use setup.

### Gaps
- I found no study isolating LiDAR point-cloud input (as opposed to RGB-D or reconstruction) for metric VQA in VLMs. Most "3D" inputs come from indoor RGB-D scans.
- VLM-3R's per-task ablation for metric tasks is not reported.
- MM-Spatial's venue (believed ICCV 2025) and full table layout were not verified from the CVF page.
