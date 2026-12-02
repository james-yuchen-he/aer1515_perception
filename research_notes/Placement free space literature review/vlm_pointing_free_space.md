# Pointing / Spatial-Affordance VLMs for Free-Space and Object Placement (2024-2026)

Context: the project uses RoboPoint to point at free space on pallets/shelves, then SAM + LiDAR to check metrically how many boxes fit. The observed problems are strong image-centre bias, points on the wrong object, and never answering "none".

Notes compiled 2026-11-19. Numbers come from primary arXiv/HTML papers unless flagged. "Verified" means read in the paper's HTML or abstract during this session. Items marked [from prior knowledge, not re-verified] were not opened this session.

---

## 1. RoboPoint and Where2Place: definition, scoring, dataset size, baseline accuracies, and follow-up results

### Takeaway
Where2Place is a small benchmark: 100 real images from homes and offices, with a 30-image "hard" subset of unseen relation types. It is scored as the **percentage of predicted 2D points that land inside a human-drawn target mask**. It does not check object size, fit, depth, or whether the scene has no valid region. RoboPoint scored 46.8% against GPT-4o's 29.1%. By 2025-26, fine-tuned embodied VLMs report about 54-75% (RoboBrain 2.0-32B 73.6, OmniEVA 75.0, RoboRefer-2B-RFT 71.0, Embodied-R1 69.5, iFlyBot 70.3). Cross-paper numbers for the same baseline differ by up to 3x, so protocol sensitivity is large.

### Cited Findings
**RoboPoint paper (Yuan et al.). arXiv 2406.10721, CoRL 2024 [venue from prior knowledge; project page robo-point.github.io]**
- Where2Place: **100 real-world images** from homes and offices. One group wrote an instruction describing a vacant region relative to other objects. A separate group drew a **target mask** for each instruction. — [RoboPoint arXiv HTML](https://arxiv.org/html/2406.10721v1)
- **Where2Place (h)**: a 30-example subset with relation types absent from the synthetic training data. — [RoboPoint](https://arxiv.org/html/2406.10721v1). iFlyBot describes the split as 70 seen / 30 unseen, scored as the share of predicted points that are correct per image. — [iFlyBot-VLM](https://arxiv.org/html/2511.04976v1)
- Metric: "percentage of predicted points within the target mask". Table 2 reports the mean ± std over 3 runs. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- Training data: about 10K procedurally generated scenes, giving ~660K (image, relation) pairs: 347K object-reference and 320K free-space-reference. It is mixed with 665K LLaVA-v1.5 VQA conversations and 100K LVIS examples. Object assets: over 8K instances in 262 ACRONYM categories. Training took 40 h on 16 A100s. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- **Table 2 (% of points inside the mask):**
  - Qwen-VL: RoboRefIt 24.08, Where2Place 10.49, W2P(h) 9.90
  - LLaVA-NeXT-34B: 19.91 / 15.02 / 14.76
  - SpaceLLaVA: 21.30 / 11.84 / 12.10
  - GPT-4o: 15.28 / 29.06 / 27.14
  - GPT-4o-ICL: 9.01 / 14.46 / 14.83
  - **RoboPoint: 49.82 / 46.77 / 44.48**

  — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- Ablation: removing the free-space ("space reference") data drops Where2Place from 46.77 to **13.21**. Training on 10% of the data gives 15.71, removing VQA gives 28.28, and removing LVIS gives 34.27. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- Baselines were prompted by overlaying axes on the image and asking for a bounding box, from which points were sampled. In-context learning gave **zero** accuracy for Qwen-VL and LLaVA-NeXT. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- Real-robot manipulation (10 trials per task). RoboPoint beat GPT-4V, PIVOT and Qwen-VL on every task, for example "below pepper" 8/10 vs GPT-4V 4/10. The abstract claims +21.8% affordance accuracy and +30.5% task success over GPT-4o/PIVOT. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- Stated limitations: **no confidence estimates for points; the number of output points is not controllable**. Navigation targets between appliances failed (1/5 for fridge↔oven and oven↔drawer). — [RoboPoint](https://arxiv.org/html/2406.10721v1)

**Follow-up results on Where2Place (2024-2026)**
| Model | Where2Place | Source |
|---|---|---|
| Molmo-7B-D | 45.0 | [Gemini Robotics report, Table 3](https://arxiv.org/html/2503.20020) |
| Molmo-72B | 63.8 | [Gemini Robotics report](https://arxiv.org/html/2503.20020) |
| Gemini Robotics-ER (1.0) | 45.0 | [Gemini Robotics report](https://arxiv.org/html/2503.20020) |
| Gemini 2.0 Flash / 2.0 Pro Exp | 33.8 / 38.8 | [Gemini Robotics report](https://arxiv.org/html/2503.20020) |
| GPT-4o / GPT-4o-mini / Claude 3.5 Sonnet | 20.6 / 13.8 / 16.2 | [Gemini Robotics report](https://arxiv.org/html/2503.20020) |
| RoboBrain 1.0-7B | 53.04 | [RoboBrain 2.0 report](https://arxiv.org/html/2507.02029) |
| RoboBrain 2.0-7B / 32B | 63.59 / 73.59 | [RoboBrain 2.0 report](https://arxiv.org/html/2507.02029) |
| Gemini-2.5-Pro | 42.38 (RoboBrain2.0) / 61.9 (RoboRefer) / 28.60 (OmniEVA) | [RoboBrain 2.0](https://arxiv.org/html/2507.02029); [RoboRefer](https://arxiv.org/html/2506.04308); [OmniEVA](https://arxiv.org/html/2509.09332) |
| Qwen2.5-VL-72B | 39.92 | [RoboBrain 2.0](https://arxiv.org/html/2507.02029); [OmniEVA](https://arxiv.org/html/2509.09332) |
| Qwen2.5-VL-7B | 31.11 (Embodied-R1) / 10.99 (OmniEVA) | [Embodied-R1](https://arxiv.org/html/2508.13998); [OmniEVA](https://arxiv.org/html/2509.09332) |
| Cosmos-Reason1-7B | 5.51 | [RoboBrain 2.0](https://arxiv.org/html/2507.02029) |
| RoboRefer 2B-SFT / 8B-SFT / 2B-RFT | 66.0 / 70.0 / 71.0 | [RoboRefer, NeurIPS 2025](https://arxiv.org/html/2506.04308) |
| FSD | 45.81 | [Embodied-R1](https://arxiv.org/html/2508.13998) |
| Embodied-R1 (3B) | 69.50 | [Embodied-R1, ICLR 2026](https://arxiv.org/html/2508.13998) |
| RoboPoint (re-evaluated) | 46.01 (Embodied-R1) / 46.80 (OmniEVA, RoboRefer) | [Embodied-R1](https://arxiv.org/html/2508.13998); [OmniEVA](https://arxiv.org/html/2509.09332) |
| OmniEVA-Base | 74.95 | [OmniEVA](https://arxiv.org/html/2509.09332) |
| Magma-8B / VeBrain-8B / InternVL3-8B / InternVL3-78B | 10.89 / 11.34 / 12.68 / 21.74 | [OmniEVA Table 2](https://arxiv.org/html/2509.09332) |
| iFlyBot-VLM | 70.3 (Qwen3-VL-8B listed at 21.2) | [iFlyBot-VLM](https://arxiv.org/html/2511.04976v1) (from search snippet; table not opened) |
| Molmo2 (4B base) / Molmo2-ER | 18.0 / 54.0 | [MolmoAct2 paper, Table 3](https://arxiv.org/html/2605.02881) |
| Gemini Robotics-ER 1.5 Thinking | 59.0 | [MolmoAct2 paper](https://arxiv.org/html/2605.02881) |
| GPT-5 | 37.0 | [MolmoAct2 paper](https://arxiv.org/html/2605.02881) |
| Qwen3-VL-4B / 8B | 63.0 / 63.0 (MolmoAct2); 67.7 for 4B (RoboPIN) | [MolmoAct2](https://arxiv.org/html/2605.02881); [RoboPIN](https://arxiv.org/pdf/2606.15753) (search snippet only) |
| Embodied-R1.5 | 74 | [SOTA2 leaderboard aggregator](https://www.sota2.com/research/sota/embodied-pointing-and-location-on-where2place-test) (unverified, not primary) |

- RoboBrain 2.0 says it "manually screened and excluded" several incorrect Where2Place test cases, so its numbers are on a modified test set. — [RoboBrain 2.0](https://arxiv.org/html/2507.02029)
- Embodied Arena reports that the top three Where2Place models (RoboBrain2.0, Embodied-R1, RoboRefer) are all fine-tuned on pointing data. They argue these models may **overfit**, since they do much worse on the harder VABench-Point. — [Embodied Arena, arXiv 2509.15273](https://arxiv.org/pdf/2509.15273) (from search summary; the PDF body could not be parsed)

### Inferences
- Where2Place has only 100 images and a fixed mask. The best models now reach 70-75, and the specialised models are probably close to overfitting the RoboPoint-style data distribution. Molmo2-ER and RoboRefer train on RoboPoint data directly ([MolmoAct2](https://arxiv.org/html/2605.02881) lists a 700K "RoboPoint pointing corpus"). Where2Place scores therefore say little about pallets or warehouse shelves.
- The spread for the *same* model across papers is too large to compare numbers across papers. Gemini-2.5-Pro ranges 28.6-61.9, Qwen3-VL-8B 21.2-63.0, and Qwen2.5-VL-7B 11.0-31.1. The likely causes are prompt wording, the coordinate convention ((x,y) vs (y,x), 0-1 vs 0-100 vs 0-1000 vs pixels), and parse failures counted as 0. Run every candidate under one harness on in-domain data.
- Molmo2's 18.0 vs Molmo-72B's 63.8 suggests that the base Molmo2 (as evaluated by Ai2's MolmoAct2 team) does poorly on relational free-space prompts without ER fine-tuning. Molmo2-ER (54.0) restores this but is still below Qwen3-VL (63) and GR-ER 1.5 (59) on this benchmark.

### Gaps
- The Where2Place statistics on mask size or image location (for example, whether targets cluster near the image centre) were not found. A centre-point baseline score has not been published as far as I found. Recommended project experiment: score a constant "image centre" prediction on Where2Place and on the project's own data.
- The Gemini Robotics-ER 1.5 per-benchmark Where2Place number in Google's own report sits in Figure 10 (image only). The 59.0 above is Ai2's re-run, not Google's figure. — [Gemini Robotics 1.5 report](https://arxiv.org/html/2510.03342v3)
- The iFlyBot, RoboPIN and PokeVLA tables were seen only via search snippets.

---

## 2. Other pointing models: Molmo/PixMo, Molmo2/Molmo2-ER, Gemini Robotics-ER, RoboBrain, MolmoAct, Magma, SpatialBot, RoboRefer, Embodied-R1, and others

### Takeaway
The main open-weight pointing families are Molmo/Molmo2(-ER) (Ai2), RoboBrain 2.0 (BAAI), RoboRefer (NeurIPS 2025) and Embodied-R1 (ICLR 2026). The main closed one is Gemini Robotics-ER 1.5/1.6. On the placement-specific benchmark (RefSpatial-Bench Placement), the best published numbers are about 53-54% (RoboRefer-8B/2B-RFT, RoboBrain2.0-32B), against about 24-32% for Gemini-2.5-Pro and 9% for RoboPoint. RoboPoint is now clearly outdated as a free-space pointer.

### Cited Findings
**Molmo / PixMo-Points (Deitke et al., Ai2). arXiv 2409.17146, CVPR 2025 [venue from prior knowledge]**
- PixMo-Points: **2.3M question-point pairs from 223K images**. Annotators pointed at every instance of an object. There are also 79K point-explanation annotations. — [Molmo paper](https://arxiv.org/html/2409.17146)
- The data includes **"not present" negatives** so the model learns to handle absent objects. In principle Molmo is trained to abstain, unlike RoboPoint. — [Molmo paper](https://arxiv.org/html/2409.17146)
- Output: plain-text `<point>`/`<points>` tags with coordinates normalised to 0-100, ordered top-down and left-to-right. — [Molmo paper](https://arxiv.org/html/2409.17146)
- Pointing F1 (493-example eval): Molmo-72B 75.2, 7B-D 74.3. **7B-D drops to 58.1 when evaluated with 36 crops** (train/test crop mismatch), which shows sensitivity to resolution handling. — [Molmo paper](https://arxiv.org/html/2409.17146)

**Molmo2 (Ai2). arXiv 2601.10611 (v4, Apr 2026)**
- Point-Bench average: Molmo2-8B 68.7, 4B 67.7. Gemini-Robotics-ER-1.5 scores 67.1, Gemini-2.5-Pro 62.8, Qwen3-VL-235B 58.3, Molmo-72B 63.8, Poivre-7B 67.5, and humans 89.1. A footnote says an earlier report version had inflated scores due to an eval bug. — [Molmo2](https://arxiv.org/html/2601.10611)
- Up to 24 crops at inference. During SFT, 30% of pointing images use 24 crops for high-resolution generalisation. Points are text with normalised x/y plus an object ID. — [Molmo2](https://arxiv.org/html/2601.10611)
- Where2Place and abstention are not reported in the Molmo2 paper. — [Molmo2](https://arxiv.org/html/2601.10611)

**Molmo2-ER (in the MolmoAct2 paper, arXiv 2605.02881, May 2026; HF `allenai/Molmo2-ER`)**
- Molmo2-4B further trained on **about 3.3M embodied-reasoning samples**: RoboPoint pointing corpus (700K), LVIS detection (100K), RefSpatial, SAT, RoboPoint-QA, VSI-590K, SIMS-VSI, RoboVQA, SenseNova-SI, CLEVR 50K, GRiD-3D. — [MolmoAct2](https://arxiv.org/html/2605.02881); [Ai2 blog](https://allenai.org/blog/molmoact2)
- Table 3 results, Molmo2-ER vs GR-ER 1.5 Thinking vs GPT-5 vs Qwen3-VL-8B:
  - Point-Bench: 77.3 / 71.6 / 43.6 / 64.2
  - RefSpatial: 52.5 / 48.5 / 23.5 / 47.5
  - RoboSpatial-Pointing: 32.0 / 31.1 / 19.0 / 56.6
  - **Where2Place: 54.0 / 59.0 / 37.0 / 63.0**
  - Average over 13 ER benchmarks: 63.8 / 61.3 / 57.9 / 61.0

  — [MolmoAct2](https://arxiv.org/html/2605.02881)
- Note: the MolmoAct2 paper lists Point-Bench 76.9 for Molmo2, while the Molmo2 paper reports 67.7-68.7. The protocol or version likely differs. Flagged.

**Gemini Robotics-ER (Google DeepMind)**
- Gemini Robotics-ER 1.0 (arXiv 2503.20020, Mar 2025). The pointing metric is binary: 1 if the point is inside the GT mask. Results:
  - Gemini Robotics-ER: Paco-LVIS 71.3, Pixmo-Point 49.5, Where2Place 45.0
  - Molmo-72B: 47.1 / 12.5 / 63.8
  - GPT-4o: 16.2 / 5.0 / 20.6

  — [Gemini Robotics report](https://arxiv.org/html/2503.20020)
- Gemini Robotics-ER 1.5 (arXiv 2510.03342, Sep 2025) evaluates on 15 ER benchmarks incl. Point-Bench, RefSpatial, RoboSpatial-Pointing and Where2Place. It claims the top aggregate (>60) over GPT-5 and GR-ER 1.0. Per-benchmark numbers are only in a figure. — [DeepMind blog](https://deepmind.google/discover/blog/gemini-robotics-15-brings-ai-agents-into-the-physical-world/); [Gemini Robotics 1.5 report](https://arxiv.org/html/2510.03342v3); [Google developers blog](https://developers.googleblog.com/en/building-the-next-generation-of-physical-agents-with-gemini-robotics-er-15/)
- Gemini Robotics-ER 1.6 (Apr 14, 2026) claims improved pointing, counting and success detection over ER 1.5 and Gemini 3.0 Flash. In a qualitative example, **ER 1.6 declines to point at absent items (wheelbarrow, drill), while ER 1.5 hallucinates a wheelbarrow**. No pointing accuracy numbers are given. — [DeepMind ER 1.6 blog](https://deepmind.google/blog/gemini-robotics-er-1-6)

**RoboBrain 2.0 (BAAI). arXiv 2507.02029 (tech report)**
- 7B / 32B results:
  - Where2Place: 63.59 / 73.59
  - RefSpatial-Bench Location / Placement: 36.0/29.0 and 54.0/54.0
  - ShareRobot-Affordance: 28.05 / 35.28
  - RoboSpatial: 54.23 / 72.43

  Gemini-2.5-Pro on the same tests: W2P 42.38, RefSpatial Loc/Pla 44.58/31.73. — [RoboBrain 2.0](https://arxiv.org/html/2507.02029)
- RoboBrain 2.5 appears as a baseline in SpatialPoint, where it scores 0.741 on RoboAfford-Eval touchable points but only DirPt 0.080 on air (free-space) points. — [SpatialPoint](https://arxiv.org/html/2603.26690)

**RoboRefer (Zhou et al.). NeurIPS 2025 — [proceedings](https://papers.neurips.cc/paper_files/paper/2025/hash/29416b66c2149872b9d1415a3fd2c5e0-Abstract-Conference.html), [project](https://zhoues.github.io/RoboRefer)**
- RefSpatial dataset: about 2.5M samples and 20M QA pairs, 31 spatial relations, up to 5-step reasoning. — [RoboRefer](https://arxiv.org/html/2506.04308)
- **RefSpatial-Bench**: 200 real images split into **Location (100)** and **Placement (100)**. 77 images use unseen relation combinations, and over 70% need multi-step reasoning. Metric: success rate of points inside the mask. — [RoboRefer](https://arxiv.org/html/2506.04308)
- RefSpatial-Bench results, Location / **Placement** / Unseen:
  - Gemini-2.5-Pro 46.96 / **24.21** / 27.14
  - RoboPoint 22.87 / **9.27** / 8.40
  - Molmo-7B 21.91 / **12.85** / 12.23
  - Molmo-72B 45.77 / **14.74** / 21.24
  - SpaceLLaVA 5.82 / 4.31 / 4.02
  - RoboRefer-8B-SFT 52 / **53** / 37.66
  - RoboRefer-2B-RFT 52 / **54** / 41.56

  — [RoboRefer Table 2](https://arxiv.org/html/2506.04308)
- RoboRefIt: RoboPoint 49.8, RoboRefer-8B 75.9. RoboSpatial: RoboPoint 41.3, RoboRefer-2B-RFT 71.3. — [RoboRefer](https://arxiv.org/html/2506.04308)
- RoboRefer uses a depth encoder with SFT, then RFT with metric-sensitive process rewards. It still outputs **2D image points that need depth to lift to 3D**. — [RoboRefer](https://arxiv.org/html/2506.04308)

**Embodied-R1 (Yuan et al.). ICLR 2026, arXiv 2508.13998**
- A 3B model trained with RL to output points for four abilities: REG (object), **RRG (free-space region from relational language)**, OFG (functional part) and VTG (visual trace). — [Embodied-R1](https://arxiv.org/html/2508.13998)
- Table 2, RoboRefIt / Where2Place / VABench-Point / Part-Afford:
  - Embodied-R1: 85.58 / 69.50 / 66.00 / 56.63
  - RoboPoint: 49.82 / 46.01 / 19.09 / 27.60
  - FSD: 56.73 / 45.81 / 61.82 / 9.55
  - Qwen2.5-VL: 74.90 / 31.11 / 9.89 / 23.42
  - RoboBrain-7B: 10.10 / 16.60 / 7.00 / 25.25
  - GPT-4o: 15.28 / 29.06 / 9.30 / 10.15

  — [Embodied-R1](https://arxiv.org/html/2508.13998)
- RRG reward: point-in-mask plus an auxiliary distance-to-region-centre reward. — [Embodied-R1](https://arxiv.org/html/2508.13998)

**OmniEVA (arXiv 2509.09332)**: reports Where2Place 74.95 and RoboRefIt 91.19, plus an in-house Where2Fit (see Q4). — [OmniEVA](https://arxiv.org/html/2509.09332)

**Magma (Microsoft). arXiv 2502.13130, CVPR 2025 [venue from prior knowledge]**: pretrained with Set-of-Mark (actionable objects) and Trace-of-Mark (motion traces). — [Magma abstract](https://arxiv.org/abs/2502.13130). OmniEVA measures Magma-8B at only 10.89 on Where2Place and 4.95 on RoboRefIt. — [OmniEVA](https://arxiv.org/html/2509.09332)

**SpatialPoint (arXiv 2603.26690, Mar 2026)** is directly relevant: it predicts **(u, v, Z) metric camera-frame points from RGB-D**, including "air points" for placement.
- Air-point results: DirPt 0.507, MetPt@5cm 0.335, MeanErr 6.81 cm. RoboBrain 2.5 scores DirPt 0.080 (30.3 cm error) and Qwen3-VL-4B 0.053 (54.7 cm).
- Data: about 2.6M RGB-D QA pairs, of which about 0.72M are air points.

— [SpatialPoint](https://arxiv.org/html/2603.26690)

**PointArena / Point-Bench (arXiv 2505.09990)**: about 1,000 pointing tasks in 5 reasoning categories. Molmo-72B led the original paper. — [PointArena abstract](https://arxiv.org/abs/2505.09990)

### Inferences
- For the project, the strongest open-weight candidates for "point at free space for placement" are **RoboRefer (2B/8B; best published Placement score)**, **RoboBrain 2.0-7B/32B**, **Embodied-R1-3B**, and **Molmo2-ER**. Molmo2-ER is already installed in the user's environment and is the only one with explicit "not present" training heritage (PixMo).
- RefSpatial-Bench "Placement" is a closer proxy for the pallet/shelf task than Where2Place, because it focuses on placement and multi-step relations.
- SpatialPoint is the closest model to the project's SAM+LiDAR idea: it adds depth and scores metric error. Its numbers show that general and embodied VLMs that are strong on 2D hit-rate are very poor at metric free-space points.

### Gaps
- **MolmoAct (Ai2, 2025)** and **SpatialBot (ICRA 2025)**: no Where2Place or RefSpatial pointing numbers were found this session.
- The Embodied Arena per-model numbers could not be extracted (the PDF was not parseable).
- Gemini Robotics-ER 1.5 and 1.6 per-benchmark numbers from Google's own report are not in text form.
- RoboBrain 2.0 and RoboRefer report RoboRefIt/W2P with different test-set handling, so their numbers are not strictly comparable.

---

## 3. Known failure modes: centre bias, hallucinated free space, lack of abstention, prompt sensitivity, low resolution

### Takeaway
The literature supports **lack of abstention and hallucinated targets** (Gemini ER report and ER 1.6 blog), **occupancy-unaware free-space points** (SpatialPoint), **resolution and crop sensitivity** (Molmo), **systematic coordinate bias from positional-encoding failure at high resolution**, **overfitting of pointing-specialised models**, and large **protocol and prompt sensitivity**. I found **no paper that documents an image-centre bias for RoboPoint or Where2Place specifically**. The project's own observation would be a novel, reportable finding.

### Cited Findings
- **No abstention in RoboPoint**: no confidence estimates and an uncontrollable number of points. — [RoboPoint](https://arxiv.org/html/2406.10721v1). Where2Place and RefSpatial-Bench contain no "no valid region" cases (every item has a target mask). — [RoboPoint](https://arxiv.org/html/2406.10721v1); [RoboRefer](https://arxiv.org/html/2506.04308)
- **Hallucinated pointing at absent entities**: Gemini Robotics 1.5 auto-red-teaming found that asking the ER model to point at an entity not in the scene produced a hallucinated answer. Training on red-teaming data mitigates this. — [Gemini Robotics 1.5 report](https://arxiv.org/html/2510.03342v3)
- ER 1.5 hallucinates a wheelbarrow; ER 1.6 correctly declines. — [DeepMind ER 1.6 blog](https://deepmind.google/blog/gemini-robotics-er-1-6)
- **Molmo trained with "not present" negatives**, the only open pointing dataset I confirmed with explicit negatives. — [Molmo](https://arxiv.org/html/2409.17146)
- **Occupancy and free-space failures**: SpatialPoint's air-point taxonomy names three failures. The first is relational direction misinterpretation. The second is "weak image support for free-space targets", especially near image boundaries. The third is "**occupancy-awareness failure**", where the relation is roughly right but the point lands inside or too close to occupied space. For touchable points it lists "fine-grained constraint error" (right side of the object but not truly vacant) and "relational grounding error" (wrong reference object). — [SpatialPoint](https://arxiv.org/html/2603.26690)
- **Wrong reference object / relational errors in RoboPoint**: a later paper reports that RoboPoint "often makes incorrect predictions in tasks involving spatial understanding". — [FSD "From Seeing to Doing", arXiv 2505.08548](https://arxiv.org/html/2505.08548v2) (search snippet; exact context not read)
- **Spatial-relation and distance errors in general VLMs**: Gemini-2.5-Pro "struggles with 3D spatial relations involving distance" and scores lowest on Placement. SFT pointing models "overfit the training distribution"; RFT adds +9.1 on unseen combinations. — [RoboRefer](https://arxiv.org/html/2506.04308)
- **Overfitting of pointing specialists**: they top Where2Place but drop on VABench-Point. — [Embodied Arena](https://arxiv.org/pdf/2509.15273) (search summary)
- **Reward hacking in RL pointing**: Embodied-R1's trace model learned to output 2 collinear points until exactly 8 were required. — [Embodied-R1](https://arxiv.org/html/2508.13998)
- **Resolution and crop sensitivity**: Molmo-7B-D pointing F1 falls from 74.3 to 58.1 with 36 crops instead of the training crop count. — [Molmo](https://arxiv.org/html/2409.17146). Molmo2 trains 30% of pointing images at 24 crops to fix high-resolution generalisation. — [Molmo2](https://arxiv.org/html/2601.10611)
- **Systematic, directional coordinate bias**: high-resolution inputs weaken visual positional encodings, giving predictable directional errors. A training-free "Vision-PE Shuffle Guidance" fix is proposed (evaluated on ScreenSpot-Pro). — [Tao et al., arXiv 2510.22102, ACL Findings 2026](https://arxiv.org/abs/2510.22102); [ACL Anthology](https://aclanthology.org/2026.findings-acl.1034/)
- **Downward bias in GUI clicking**: a model misclicks about half the time, often one patch below the target, with high confidence. This is attributed to late-layer selection. — [OpenReview x9OafoIMhT](https://openreview.net/forum?id=x9OafoIMhT)
- VLM-generated "fixation" points show a **centre-biased pattern under free-view goals**. That is a gaze-prediction setting, not coordinate grounding. — [arXiv 2609.05517](https://arxiv.org/pdf/2609.05517) (search snippet only)
- **Prompt and protocol sensitivity**: GPT-4o-ICL has ±6.45 std on RoboRefIt and in-context learning yields 0% for Qwen-VL and LLaVA-NeXT. — [RoboPoint](https://arxiv.org/html/2406.10721v1). The same model's Where2Place score varies 2-3x across papers (see the Q1 table).

### Inferences
- The observed RoboPoint centre bias is plausibly a learned prior. RoboPoint's procedurally generated scenes place targets mostly around the image centre. The positional-encoding bias literature also gives a mechanism for systematic shifts. Neither is confirmed for RoboPoint specifically.
- "Never says none" follows from training. RoboPoint's data and loss contain no negatives. Molmo/PixMo has negatives, and Gemini ER only gained abstention after red-teaming data (ER 1.6). For a pallet "is there room?" task, the project should add an explicit verification stage rather than rely on any pointer to abstain. The project's SAM+LiDAR stage can act as that stage.
- "Points at wrong objects" matches SpatialPoint's "relational grounding error" and RoboRefer's multi-step relation failures.

### Gaps
- No primary-source study measuring image-centre bias in pointing VLMs (RoboPoint, Molmo, RoboRefer) on free-space tasks was found. No benchmark measuring abstention for **free-space** pointing ("there is no room") was found. The closest REC-style benchmark with no-target cases is gRefCOCO / GRES (Liu et al., CVPR 2023, [arXiv 2306.00968](https://arxiv.org/abs/2306.00968)) [from prior knowledge, not re-verified this session]. It concerns objects, not free space.
- Systematic prompt-sensitivity studies for pointing (paraphrase robustness) were not found.

---

## 4. Work that verifies whether a pointed free-space region actually fits a given object (metric verification)

### Takeaway
Standard 2D pointing benchmarks (Where2Place, RefSpatial-Bench, RoboRefIt, Point-Bench) score only point-in-mask hit-rate. A few 2025-26 works add fit, collision, or metric checks:
- **OmniEVA's Where2Fit**: 464 table-top samples covering object dimensions, fit and collision; the metric is not described in the text I read.
- **SpatialPoint**: metric 3D error, MetPt@5cm.
- **PlaceIt3D (ICCV 2025)**: 3D placement validity in point clouds.
- **ReRef-3D**: rejects off-table or colliding placements.
- **LayoutVLM (CVPR 2025)** and **ElasticFit**: collision-free and in-boundary scores.

None performs the project's exact check: a 2D VLM point, lifted to a metric region, then a count of how many boxes of a given size fit.

### Cited Findings
- **Where2Fit (in OmniEVA, arXiv 2509.09332)**: real tables from offices, conference rooms, pantries and workstations, clutter ranging from empty to dense. **464 samples: 200 generation tasks (predict points) and 264 judgment tasks (will this point cause a collision?)**. Constraints include object dimensions, fit within the available space, and collision avoidance. The scoring method is not described in the text I read. — [OmniEVA Appendix E.3.2](https://arxiv.org/html/2509.09332)
- Where2Fit results:
  - OmniEVA-Base 78.14
  - RoboBrain2.0-32B 59.23, RoboBrain2.0-7B 32.99
  - **RoboPoint 56.64**
  - Gemini-2.5-Pro 41.82, Qwen2.5-VL-72B 41.49, InternVL3-78B 41.16, Cosmos-Reason1-7B 38.86
  - GPT-4o 37.15
  - Magma-8B 28.45

  — [OmniEVA Table 2](https://arxiv.org/html/2509.09332)
- **SpatialPoint** air-point metrics: DirPt (relation correct), **MetPt@5cm** (metric distance satisfied), FullPt (both), and MeanErr in cm. Touchable points report depth MAE (mm). Inputs are RGB-D with monocular depth (Depth Anything 3) for training data. — [SpatialPoint](https://arxiv.org/html/2603.26690)
- **PlaceIt3D (ICCV 2025)**: given a 3D scene point cloud, a 3D asset and a language prompt, predict a valid placement that respects semantic and geometric constraints (free space, occlusion, relations). — [PlaceIt3D GitHub](https://github.com/nianticlabs/placeit3d)
- **ReRef-3D (arXiv 2608.16011)**: tabletop placement from relational referring expressions. Validity checks reject placements off the table or colliding with objects. The reported numbers seen via search conflict (about 80% vs 2.5% for PlaceIt3D variants). — [ReRef-3D](https://arxiv.org/html/2608.16011) (not read in full; flagged)
- **LayoutVLM (CVPR 2025)**: 3D layout from VLMs with differentiable optimisation, scored by Collision-Free Score and In-Boundary Score. — [LayoutVLM CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Sun_LayoutVLM_Differentiable_Optimization_of_3D_Layout_via_Vision-Language_Models_CVPR_2025_paper.pdf)
- **ElasticFit (arXiv 2610.07460)**: fit-aware 3D insertion using VLM reasoning, with a bounding-box-level collision, support and boundary feasibility check and a Collision-Free Rate metric. — [ElasticFit](https://arxiv.org/html/2610.07460)
- RoboRefer and RoboPoint both output 2D points that "need depth conversion" before use. — [RoboRefer](https://arxiv.org/html/2506.04308)

### Inferences
- RoboPoint does relatively well on Where2Fit (56.6, beating Gemini-2.5-Pro and RoboBrain2.0-7B). This suggests that its synthetic free-space training transfers somewhat to "fit"-style table tasks, but it is still far below OmniEVA (78.1).
- The project's pipeline adds a metric verification layer: VLM point, then SAM region, then LiDAR plane and extents, then box count. This sits in a gap between 2D hit-rate benchmarks and full 3D placement benchmarks (PlaceIt3D, LayoutVLM). No prior work evaluating "how many boxes of size S fit in the region pointed at by a VLM" was found. This framing is a reasonable novelty claim, with the caveat that the search was not exhaustive.

### Gaps
- The Where2Fit scoring metric and its public availability are not known.
- No warehouse, pallet or shelf-specific free-space pointing benchmark was found.

---

## 5. Set-of-Marks prompting vs direct pointing

### Takeaway
I found **no controlled head-to-head study** of Set-of-Mark (SoM) prompting against direct coordinate output on the same free-space pointing benchmark. The evidence is indirect. Mark- and visual-prompting pipelines (MOKA, PIVOT) argue that VLMs are better at multiple choice than at continuous coordinates. RoboPoint beats PIVOT in downstream robot tasks. Magma, pretrained with SoM/ToM, performs poorly on Where2Place.

### Cited Findings
- **Set-of-Mark prompting** (Yang et al., 2023): overlays numbered marks on segmented regions so GPT-4V can reference them. — [arXiv 2310.11441](https://arxiv.org/abs/2310.11441) [from prior knowledge, not re-fetched]
- **MOKA (RSS 2024)**: uses SoM-style marks because "VLMs are better at multiple-choice problems than directly producing continuous-valued locations". — [MOKA arXiv 2403.03174](https://arxiv.org/pdf/2403.03174); [RSS 2024 proceedings](https://www.roboticsproceedings.org/rss20/p062.pdf)
- RADAR criticises 2D mark-based affordances (MOKA) for relying on noisy depth heuristics to lift points to 3D. — [RADAR arXiv 2603.11811](https://arxiv.org/pdf/2603.11811)
- **PIVOT** (iterative visual prompting) vs RoboPoint in real-robot tests: RoboPoint wins 6/10 vs 1/10 (inside cup) and 7/10 vs 1/10 (plate↔bowl). In navigation, however, PIVOT beats RoboPoint on fridge↔oven (3/5 vs 1/5) and oven↔drawer (2/5 vs 1/5). — [RoboPoint](https://arxiv.org/html/2406.10721v1). PIVOT: Nasiriany et al., ICML 2024, [arXiv 2402.07872](https://arxiv.org/abs/2402.07872) [from prior knowledge].
- In RoboPoint, GPT-4o baselines were given an axis-overlay visual prompt and asked for boxes, a form of visual prompting. GPT-4o scored 29.06 on Where2Place vs RoboPoint's 46.77. — [RoboPoint](https://arxiv.org/html/2406.10721v1)
- **Magma** is pretrained with SoM and Trace-of-Mark — [Magma](https://arxiv.org/abs/2502.13130) — yet scores 10.89 on Where2Place when asked for direct points. — [OmniEVA](https://arxiv.org/html/2509.09332)

### Inferences
- For the project, a cheap SoM-style variant would overlay a grid or SAM-segmented candidate free-space regions on the pallet image and ask a VLM to choose a mark, or "none". This could reduce centre bias, because the model picks from enumerated candidates rather than regressing coordinates. It also gives a natural abstention option. This is an untested hypothesis in the literature for free-space pointing and would be a useful ablation for the course project.
- Navigation targets between large objects favoured PIVOT's iterative sampling over RoboPoint. This hints that mark/iterative methods may help on large, open free-space regions such as pallets, but the evidence is thin (5 trials).

### Gaps
- No paper directly compares SoM (or grid marks) with direct pointing on Where2Place, RefSpatial-Bench or a placement benchmark.
- MOKA's own ablations (marks vs raw coordinates) were not read in detail.
