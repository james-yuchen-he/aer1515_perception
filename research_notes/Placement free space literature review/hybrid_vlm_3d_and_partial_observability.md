# Hybrid VLM-semantics + 3D-geometry systems, and evaluation under partial observability / abstention

Scope note: the project pipeline is RoboPoint (points at free space) -> SAM mask -> LiDAR plane fit + occupancy grid with shadow/unknown cells -> count boxes that fit. An earlier stage reproduced STaR (arXiv 2602.09255) on CODa.

How to read the tags:
- **[verified]**: I checked the claim against the abstract, HTML or search snippet during this session.
- **[prior knowledge]**: the claim comes from well-known papers I did not re-open this session. The arXiv IDs and venues are what I believe to be correct, but they should be spot-checked before citing.
- **[uncertain]**: I have specific doubts about the claim.

---

## Q1. 3D scene-graph / open-vocabulary mapping: can these systems answer metric free-space or "fit" queries, and how do they represent free space?

### Takeaway
None of the mainstream open-vocabulary 3D mapping systems has a first-class free-space or "does X fit" query.
- **Object-centric systems** (ConceptGraphs, OpenScene, LERF, OpenMask3D) represent only occupied, semantically labeled stuff.
- **Hydra-lineage systems** (Hydra, Clio, FOUND-IT) and HOV-SG keep free space only as a *topological* navigation layer (GVD "places" or Voronoi graph), not as metric volume.
- **OK-Robot** picks a placement point on a receptacle's segmented surface, but does not check capacity.
- **3D-Mem** handles "is there room for X?" questions by having a VLM look at images, not by doing geometry.

So a pipeline of VLM point -> mask -> plane fit -> occupancy grid -> box count is a genuine gap-filler.

### Cited Findings

**STaR (the earlier reproduction target)**
- STaR = "Scalable Task-Conditioned Retrieval for Long-Horizon Multimodal Robot Memory." Authors are Yuan, Zhang, Mohammadi, Li, Shan and Waslander (TRAILab). It is an arXiv preprint (v2 dated Feb 12 2026) with no peer-reviewed venue listed. **[verified]** — [arXiv 2602.09255](https://arxiv.org/abs/2602.09255)
  - It builds a task-agnostic multimodal long-term memory (object attributes, spatial relations, dynamic events).
  - It retrieves from that memory with an Information-Bottleneck-based task-conditioned retrieval.
  - It is evaluated on NaVQA (indoor/outdoor campus) and WH-VQA (Isaac Sim warehouse), and deployed on a Husky robot.
  - The abstract says nothing about unanswerable questions, occlusion or uncertainty.

**ConceptGraphs (Gu et al., ICRA 2024)** **[prior knowledge]** — [arXiv 2309.16650](https://arxiv.org/abs/2309.16650), [project](https://concept-graphs.github.io/)
- It fuses class-agnostic SAM masks plus CLIP/DINO features from posed RGB-D into 3D object nodes.
- An LVLM captions each node and an LLM infers inter-object edges. The LLM planner then queries a JSON list of objects.
- There is no free-space or occupancy layer.

**HOV-SG (Werby et al., RSS 2024)** **[prior knowledge]** — [arXiv 2403.17846](https://arxiv.org/abs/2403.17846), [project](https://hovsg.github.io/)
- It is a hierarchy of floors -> rooms -> objects with open-vocabulary features.
- It adds a navigational Voronoi graph for language-conditioned navigation across multiple storeys.
- Free space is a navigation graph, not a metric free volume.

**Hydra (Hughes et al., RSS 2022)** — [arXiv 2201.13360](https://arxiv.org/abs/2201.13360) **[prior knowledge for venue]**
- Its "places" layer *is* free space. Places are obtained by sparsifying a Generalized Voronoi Diagram derived from the ESDF, and the resulting voxels are connected into a graph. **[verified via secondary description in search results]** — [Clio arXiv 2404.13696](https://arxiv.org/pdf/2404.13696v3.pdf)

**Clio (Maggio et al., RA-L 2024; venue [prior knowledge])** — [arXiv 2404.13696](https://arxiv.org/pdf/2404.13696v3.pdf)
- It builds a hierarchical 3D scene graph online with onboard compute, keeping only task-relevant objects and regions. **[verified]**
- It builds on Hydra's places graph. Each place gets the weighted CLIP feature of nearby objects. **[verified]**
- Clio selects task-relevant granularity with the **Information Bottleneck** principle, the same principle STaR's retriever uses. This is a useful connecting thread for a write-up.

**FOUND-IT (2026, arXiv)** **[verified, snippet-level]** — [arXiv 2605.25371](https://arxiv.org/pdf/2605.25371)
- It adds a places layer of *traversable* space using a ground-segmentation head on a foundation model.
- It clusters places at query time into open-set regions. This is still navigation-oriented and has no fit/capacity semantics.

**OpenScene (Peng et al., CVPR 2023)** **[prior knowledge]** — [arXiv 2211.15654](https://arxiv.org/abs/2211.15654)
- It distills 2D open-vocabulary pixel features into per-point 3D features and answers queries per point.
- Only observed surfaces carry features; there is no notion of free or unknown space.

**LERF (Kerr et al., ICCV 2023)** **[prior knowledge]** — [arXiv 2303.09553](https://arxiv.org/abs/2303.09553)
- It embeds CLIP into a NeRF to produce 3D relevancy maps.
- NeRF density implicitly models emptiness, but no paper here uses it for placement capacity.

**OK-Robot (Liu et al., 2024)** **[prior knowledge; venue uncertain]** — [arXiv 2401.12202](https://arxiv.org/abs/2401.12202), [project](https://ok-robot.github.io/)
- It is an open-vocabulary pick-and-drop system: a CLIP-feature voxel map for retrieval, AnyGrasp for grasping, and a heuristic "drop" that segments the receptacle (LangSAM) in the point cloud and chooses a point above its surface.
- The paper reports roughly 58.5% success in 10 real homes and roughly 82% in cleaner scenes **[uncertain exact numbers]**.
- Placement is a single point on the surface. It does not test whether the object fits.

**SayPlan (Rana et al., CoRL 2023)** **[prior knowledge]** — [arXiv 2307.06135](https://arxiv.org/abs/2307.06135)
- An LLM searches over a collapsible 3D scene graph (expand/contract), and a scene-graph simulator verifies plans iteratively.
- Geometry is limited to pose/navigation nodes. There is no metric free volume.

**3D-Mem (Yang et al., CVPR 2025)** **[verified]** — [arXiv 2411.17735](https://arxiv.org/abs/2411.17735), [CVPR OA](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_3D-Mem_3D_Scene_Memory_for_Embodied_Exploration_and_Reasoning_CVPR_2025_paper.html), [project](https://embodied-agi.cs.umass.edu/3dmem)
- It stores explored space as "memory snapshots," which are multi-view images of object clusters.
- It stores unexplored space as "frontier snapshots," maintained with frontier algorithms and occupancy maps.
- A VLM chooses either to answer or to navigate to a frontier.
- The paper's own example question is "is there room for a coffee table in front of the armchair?". The answer comes from VLM visual judgement, not metric geometry.

### Inferences
- Free space in the open-vocabulary scene-graph literature is almost always *topological* (places, Voronoi, traversability). It serves navigation, not containment.
- No surveyed system stores free volume with explicit unknown cells alongside semantics. The project's occupancy grid with "shadow/unknown" cells is closer to classical volumetric mapping, such as OctoMap's free/occupied/unknown tri-state (Hornung et al., Autonomous Robots 2013, [paper](https://doi.org/10.1007/s10514-012-9321-0)) **[prior knowledge]**.
- 3D-Mem shows that "room for X" questions appear in embodied-QA benchmarks, but they are answered by VLM eyeballing. A metric baseline (plane fit + occupancy + box count) is a natural comparison.

### Gaps
- I found no open-vocabulary scene-graph paper that reports accuracy on metric capacity / "how many fit" queries.
- I did not verify whether HOV-SG or ConceptGraphs follow-ups (e.g., ConceptGraphs-Detect, ConceptFusion) add free-space layers.

---

## Q2. Language-guided segmentation and lifting to point clouds (Grounded-SAM, LISA, SAM 2/3, OpenMask3D, Open3DIS, SAI3D, point-prompted SAM)

### Takeaway
The standard lift recipe is: 2D text/point-prompted masks -> back-project with depth or LiDAR -> merge across views.

SAM 3 (ICLR 2026) now handles noun-phrase text prompts natively. Long or reasoning-heavy expressions still need an MLLM front end (LISA-style, or "VLM points then SAM"). The project's RoboPoint point -> SAM mask step is exactly this "point-then-segment" pattern.

### Cited Findings

**SAM 3: Segment Anything with Concepts (Meta; ICLR 2026)** **[verified]** — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719v1), [ICLR 2026](https://iclr.cc/virtual/2026/poster/10007181)
- It takes a short noun phrase and/or image exemplars, then detects, segments and tracks *all* matching instances.
- It is a DETR-style detector plus a tracker on a shared encoder. A "presence head" decouples recognizing a concept from localizing it.
- It scores 48.8 zero-shot mask AP on LVIS, against 38.5 for the prior best. It introduces the SA-Co benchmark: 207K concepts in v1; the GitHub README says 270K, a count conflict between versions.
- The authors state it is not designed for long referring expressions or reasoning queries and suggest pairing it with an MLLM. ([v2](https://arxiv.org/html/2511.16719v2))
- Relevance: the presence head is effectively a built-in "concept is not in this image" signal, i.e., a form of abstention at the segmentation level.

**SAM 2 (Ravi et al., ICLR 2025)** **[prior knowledge]** — [arXiv 2408.00714](https://arxiv.org/abs/2408.00714)
- It takes point/box/mask prompts in images and video with memory-based propagation. It has no native text input, hence pipelines like Grounded-SAM-2.

**Grounded SAM (Ren et al., 2024 arXiv)** **[prior knowledge]** — [arXiv 2401.14159](https://arxiv.org/abs/2401.14159)
- It chains Grounding DINO (text -> boxes; Liu et al., ECCV 2024, [arXiv 2303.05499](https://arxiv.org/abs/2303.05499)) into SAM (boxes -> masks).
- This is the same front end STaR-style and ConceptGraphs-Detect-style mappers use.

**LISA (Lai et al., CVPR 2024)** **[prior knowledge]** — [arXiv 2308.00692](https://arxiv.org/abs/2308.00692)
- "Reasoning segmentation": an MLLM emits a `[SEG]` token that is decoded by a SAM decoder, which handles implicit queries.

**OpenMask3D (Takmaz et al., NeurIPS 2023)** **[prior knowledge]** — [arXiv 2306.13631](https://arxiv.org/abs/2306.13631)
- Class-agnostic 3D instance masks (Mask3D) -> top-k views -> SAM refinement -> multi-scale CLIP features per mask -> open-vocabulary 3D instance retrieval.

**Open3DIS (Nguyen et al., CVPR 2024)** **[prior knowledge]** — [arXiv 2312.10671](https://arxiv.org/abs/2312.10671)
- It combines 3D proposals with 2D-guided proposals lifted from Grounded-SAM masks across frames. This helps small or thin objects that 3D networks miss.

**SAI3D (Yin et al., CVPR 2024)** **[prior knowledge]** — [arXiv 2312.11557](https://arxiv.org/abs/2312.11557)
- Zero-shot 3D instance segmentation: superpoints plus multi-view SAM masks, merged by region growing on SAM-derived affinities.

**Point-then-segment in robotics**
- MOKA uses Grounded-SAM masks to restrict candidate keypoints before VLM selection (see Q3). **[prior knowledge]** — [arXiv 2403.03174](https://arxiv.org/abs/2403.03174)
- SpaceTools exposes SAM2 segmentation, pointing (RoboRefer), Depth Pro depth and cuboid fitting as callable tools. **[verified]** — [arXiv 2512.04069](https://arxiv.org/html/2512.04069v2)
- Molmo (Deitke et al., CVPR 2025, [arXiv 2409.17146](https://arxiv.org/abs/2409.17146)) and Gemini Robotics-ER ([Gemini Robotics tech report, arXiv 2503.20020](https://arxiv.org/abs/2503.20020)) output 2D points that demos commonly pass to SAM as point prompts. **[prior knowledge; demo-level, not a benchmarked pipeline]**

**Points vs. heatmaps**
- RoboMAP ("More than a Point," Shao et al., arXiv Oct 2025; GitHub says CoRL 2026 poster **[uncertain venue]**) argues that reducing grounding to discrete points is fragile under perceptual noise and ambiguity. It outputs adaptive affordance heatmaps that encode uncertainty.
  - It reports up to 50x speedup, 82% real-world manipulation success, and 73.0% on Where2Place (the best it reports). **[verified abstract + search snippet]** — [arXiv 2510.10912](https://arxiv.org/abs/2510.10912), [GitHub](https://github.com/xyshao23/RoboMAP)

### Inferences
- For the project, SAM-from-a-single-RoboPoint-point has a known failure mode. A point on a featureless free surface (e.g., the floor or a table top) may make SAM return the whole support plane or a fragment. Multi-point prompts, or a heatmap à la RoboMAP, are the literature's mitigations.
- SAM 3's presence score gives a cheap "nothing matching" signal that RoboPoint and Molmo lack (they always emit points).

### Gaps
- I found no paper that quantitatively evaluates "VLM point -> SAM mask" quality on free-space surfaces (as opposed to objects).
- I did not verify Grounded-SAM-2 / SAM 3 + LiDAR pipelines on outdoor datasets like CODa.

---

## Q3. VLM + geometry for manipulation and "VLM as tool caller with metric tools"

### Takeaway
2023-2024 systems split the work the same way. The VLM picks semantic anchors (marks, keypoints, parts, points). Depth or point clouds turn those anchors into 3D, and an optimizer or planner enforces geometry. Examples: MOKA, CoPa, ReKep, VoxPoser, RoboPoint.

2025-2026 work wraps the geometry in callable tools for an agentic VLM: SpatialAgent, VADAR, SpaceTools, Think3D, S-Agent, "Seeing Is Not Measuring," GCA. A consistent finding is that tool quality, especially 3D boxes and depth, bounds accuracy: "a bad box is worse than no box."

### Cited Findings

**VoxPoser (Huang et al., CoRL 2023)** **[prior knowledge]** — [arXiv 2307.05973](https://arxiv.org/abs/2307.05973)
- An LLM writes code that calls an open-vocabulary detector + segmenter on RGB-D. The code composes 3D *voxel value maps* (affordance and avoidance), and a motion planner follows them.
- It is the closest prior art to "language -> occupancy-like 3D grid."

**MOKA (Liu, Fang et al., RSS 2024)** **[verified for mark idea; rest prior knowledge]** — [arXiv 2403.03174](https://arxiv.org/abs/2403.03174), [RSS proceedings](https://www.roboticsproceedings.org/rss20/p062.pdf)
- GPT-4V selects from numbered candidate keypoints and grid tiles, which turns continuous coordinate prediction into multiple choice. The authors argue VLMs are better at multiple choice.
- Selected 2D points are lifted with depth to 3D waypoints.

**CoPa (Huang et al., IROS 2024)** **[prior knowledge]** — [arXiv 2403.08248](https://arxiv.org/abs/2403.08248)
- Coarse-to-fine Set-of-Marks grounding of grasp-relevant object parts. GPT-4V then emits spatial constraints on part geometry (vectors, surfaces from point clouds), which are solved for the post-grasp pose.

**ReKep (Huang et al., CoRL 2024)** **[prior knowledge]** — [arXiv 2409.01652](https://arxiv.org/abs/2409.01652)
- Candidate 3D keypoints come from DINOv2 features + SAM masks on RGB-D and are drawn as numbered marks.
- The VLM writes Python constraint functions over keypoint coordinates, which are optimized hierarchically in real time.

**RoboPoint (Yuan et al., CoRL 2024)** **[verified for benchmark numbers]** — [arXiv 2406.10721](https://arxiv.org/abs/2406.10721)
- It introduces Where2Place, a manually annotated benchmark of 100 real images for relational free-space reference, with a 30-example "hard" subset of unseen relations.
- Scores: RoboPoint 46.77%, GPT-4o 29.06%.
- Later papers report RoboPoint at 46.8 (RoboRefer) or 43.9 (TRACE), so cross-paper numbers vary with the eval setup. — [TRACE arXiv 2511.01999](https://arxiv.org/html/2511.01999v1)
- Downstream, predicted points are back-projected with depth for placement/navigation **[prior knowledge]**.

**RoboRefer (2025)** **[verified]** — [arXiv 2506.04308](https://arxiv.org/html/2506.04308v4)
- Where2Place 66.0 / 70.0 / 71.0 (2B-SFT / 8B-SFT / 2B-RFT), against Gemini-2.5-Pro at 61.9.
- It introduces RefSpatial-Bench, with Location and Placement subsets of 100 tasks each.

**AnyPlace (CoRL 2025)** **[verified snippet]** — [arXiv 2502.04531](https://arxiv.org/pdf/2502.04531)
- A spatial VLM proposes placement locations. A local point cloud is cropped around each, and a diffusion model predicts the placement transform. A motion planner handles collision-free execution.

**SpatialRGPT (Cheng et al., NeurIPS 2024)** **[prior knowledge]** — [arXiv 2406.01584](https://arxiv.org/abs/2406.01584)
- Region-prompted VLM with a depth "plugin" for metric region-level answers. It introduces SpatialRGPT-Bench.

**SpatialVLM (Chen et al., CVPR 2024)** **[prior knowledge]** — [arXiv 2401.12168](https://arxiv.org/abs/2401.12168)
- Metric spatial VQA data generated by lifting internet images with monocular depth.

**Code as Policies (Liang et al., ICRA 2023)** **[prior knowledge]** — [arXiv 2209.07753](https://arxiv.org/abs/2209.07753)
- The LLM writes programs calling perception APIs and NumPy geometry. This is the ancestor of tool-calling spatial agents.

**SpatialAgent (in SpatialScore, 2025)** **[verified snippet]** — [arXiv 2505.17012](https://arxiv.org/abs/2505.17012)
- A training-free multi-agent system with 9 tools in v1 and 12 in v2 (depth, camera pose, motion estimators), run in Plan-Execute and ReAct modes.
- A different "SpatialAgent" for AI City Challenge warehouse spatial QA exists at [arXiv 2507.10778](https://arxiv.org/abs/2507.10778).

**VADAR (Marsili et al., CVPR 2025)** **[prior knowledge; uncertain]** — [arXiv 2502.06787](https://arxiv.org/abs/2502.06787)
- Agents synthesize a dynamic Python API of 3D tools (depth, detection) for spatial reasoning.

**SpaceTools (Chen et al., NVIDIA/UMich, arXiv Dec 2025)** **[verified]** — [arXiv 2512.04069](https://arxiv.org/html/2512.04069v2)
- Model and training: Qwen2.5-VL-3B trained with "Double Interactive RL." The first stage is SFT on about 8k tool traces, roughly 6k from a Claude Sonnet 4.5 teacher and 2k from a pointing teacher. The second stage is GRPO with the full toolset.
- Tools: SAM2, RoboRefer pointing, Depth Pro, cuboid fitting, GraspGen, projection, and robot capture/grasp/place.
- Reported gains: about +12% over SFT and +16% over RL on RoboSpatial.
- Real-robot success:

  | System | Pick | Relational Pick | Pick & Place |
  |---|---|---|---|
  | SpaceTools | 86% (6/7) | 83% (5/6) | 86% (12/14) |
  | Claude Sonnet 4.5 + tools | 86% | 50% | 79% |
  | GPT-5 + tools | 71% | 33% | 65% |
  | π0.5 | 0% | 0% | 0% |

  Sample sizes are tiny.

**Seeing Is Not Measuring (Grange & Glantz, TUM, arXiv Sep 2026)** **[verified]** — [arXiv 2609.29073](https://arxiv.org/html/2609.29073)
- Setup: off-the-shelf Qwen3.5-4B calls detect_object_3d, project_box_to_world, distance, size and relative_direction tools. Evaluated on ReVSI-Bench (ARKitScenes).
- Results:

  | Task | No tools | WildDet3D tools | GT-oracle boxes |
  |---|---|---|---|
  | Absolute distance (MRA) | 0.46 | 0.74 | 0.94 |
  | Object size (MRA) | 0.58 | 0.61 | 0.97 |
  | Relative direction (acc.) | 25.9% | 73.4% | 80.0% |

- Weaker 3D detectors (OVMono3D, Cube R-CNN, Grounding DINO + Depth Pro) mostly fall *below* the no-tool baseline on distance: "a bad box is worse than no box at all."
- Depth Pro produced extreme outliers on large textureless surfaces, with errors up to about 10 km.
- On 23% of relative-direction questions the model called no tool and performed at chance.
- It uses no LiDAR; geometry is monocular.

**Other 2026 tool-agent papers** **[verified snippet level only]**
- Think3D lets agents explore reconstructed point clouds from new viewpoints. — [arXiv 2601.13029](https://arxiv.org/abs/2601.13029)
- S-Agent uses a Depth-Anything-3 tool for metric depth, 3D coordinates and poses. — [arXiv 2606.20515](https://arxiv.org/pdf/2606.20515)
- GCA: Geometrically-Constrained Agent. — [arXiv 2511.22659](https://arxiv.org/pdf/2511.22659)
- DeSpatial argues that perception-tool outputs must be cleaned into a unified scene representation before reasoning. — [arXiv 2610.20990](https://arxiv.org/pdf/2610.20990)
- AgenticNav lets a VLM query metric depth only at selected pixels, because dense depth images are hard for VLMs to read quantitatively. — [arXiv 2606.10577](https://arxiv.org/html/2606.10577)
- SpatialClaw uses code as the action interface. — [arXiv 2606.13673](https://arxiv.org/pdf/2606.13673)

### Inferences
- Nearly all tool-agent work uses *monocular* metric depth (Depth Pro, Depth-Anything-3) or RGB-D. LiDAR-based metric tools such as plane fitting, occupancy and fit counting are under-represented. That is a defensible contribution angle for the project.
- The "bad box worse than no box" result suggests the project should report how errors in the RoboPoint point, the SAM mask and the plane fit propagate into the final box count, rather than end-to-end accuracy alone.
- AgenticNav's finding (query metric depth at selected pixels rather than feeding dense depth) supports the project's design: the VLM gives points, and geometry is done outside the VLM.

### Gaps
- I could not identify the paper referred to as "TACO" in the assignment; no matching tool-agent paper surfaced.
- I found no tool-calling agent that uses LiDAR occupancy or "fit" tools.
- SpaceTools per-benchmark numbers were not reliably extractable.

---

## Q4. Set-of-Marks vs. direct pointing for grounding

### Takeaway
No clean, controlled head-to-head (same VLM, same tasks, SoM vs. raw coordinate pointing) was found. The evidence is indirect:
- **SoM / multiple choice** helps general-purpose VLMs that cannot point well (GPT-4V era: SoM, MOKA, CoPa, ReKep, PIVOT).
- **Native pointing models** (RoboPoint, Molmo, RoboRefer, Gemini-ER) remove the need for marks and win on free-space targets. Marks require pre-segmented candidates, and free space has no "object" to mark.
- **Heatmap outputs** are emerging as a third option that carries uncertainty.

### Cited Findings
- **Set-of-Mark prompting (Yang et al., 2023)** overlays numbered masks so GPT-4V can refer to regions by ID. **[prior knowledge]** — [arXiv 2310.11441](https://arxiv.org/abs/2310.11441)
- **MOKA** explicitly reframes coordinate generation as multiple choice over marks, because VLMs are "better at multiple-choice problems than directly producing continuous-valued locations." **[verified]** — [arXiv 2403.03174](https://arxiv.org/pdf/2403.03174)
- **PIVOT (Nasiriany et al., ICML 2024)** iteratively samples candidate actions, draws them as marks, and lets the VLM select and refine. **[prior knowledge]** — [arXiv 2402.07872](https://arxiv.org/abs/2402.07872)
- **Bare SoM without task reasoning loses context.** The iTUP paper reports that a Set-of-Marks-only baseline struggles with task completion. **[verified snippet]** — [arXiv 2505.01399](https://arxiv.org/html/2505.01399v1)
- **Pointing-VLA (arXiv Aug 2026)** argues spatial outputs should be decoded natively (points, heatmaps, traces) rather than serialized as text coordinates. It reports raising π0.5 real-robot success from 52.7% to 80.7% when used as spatial guidance. **[verified snippet; not independently checked]** — [arXiv 2608.23138](https://arxiv.org/html/2608.23138)
- **Native pointers beat general VLMs on free-space reference.** On Where2Place: RoboPoint 46.8 vs GPT-4o 29.1; RoboRefer up to 71.0 vs Gemini-2.5-Pro 61.9; RoboMAP 73.0. — [RoboPoint](https://arxiv.org/abs/2406.10721), [RoboRefer](https://arxiv.org/html/2506.04308v4), [RoboMAP](https://arxiv.org/abs/2510.10912)
- **SAM 3 recommends an MLLM for reasoning queries.** The intended complex-query pipeline is MLLM reasoning + SAM 3 grounding, i.e., the MLLM chooses and SAM 3 masks. **[verified]** — [arXiv 2511.16719v2](https://arxiv.org/html/2511.16719v2)

### Inferences
- **Free space favors pointing.** SoM requires an enumerated candidate set (masks, objects, grid tiles), and free space has no natural instances. RoboPoint-style pointing, or MOKA-style grid tiles, are the only SoM-compatible options for free space.
- **For the project's write-up, the contrast is with STaR.** STaR used SoM over *object IDs* from a scene graph. The placement pipeline needs *continuous free-space locations*, which motivates switching to pointing.
- **Proposed own ablation (not found in the literature).** Compare (i) RoboPoint points vs (ii) GPT/Gemini selecting among numbered grid cells on the fitted plane. The two arms should be scored on identical scenes.

### Gaps
- I found no published controlled ablation of SoM vs. pointing on the same model and task. Molmo's or Gemini-ER's tech reports may include one, but this was not verified.

---

## Q5. Partial observability, unknown space, uncertainty and abstention in spatial / embodied QA

### Takeaway
Classic 3D-QA benchmarks (ScanQA, SQA3D, OpenEQA) assume every question is answerable. Abstention benchmarks are new (late 2025 - 2026), and they consistently show VLMs rarely say "cannot tell":
- **AbstainEQA:** best model 42.8% abstention recall, vs humans 91.2%.
- **"Seeing Isn't Knowing":** occlusion abstention recall as low as 8.4% for GPT-5-mini; no model above 55% on both precision and recall.

Unknown space is handled in two ways:
- **Explicitly, in exploration systems:** frontiers, occupancy maps, conformal stopping (Explore-until-Confident, 3D-Mem).
- **Barely, in QA scoring.** This supports adding an explicit "cannot tell / unknown-limited" output class to the box-count metric, backed by the occupancy grid's unknown cells.

### Cited Findings

**AbstainEQA ("When Robots Should Say 'I Don't Know'"; Wu et al.)** **[verified]** — [arXiv 2512.04597](https://arxiv.org/abs/2512.04597), [CVPR 2026 OA](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_When_Robots_Should_Say_I_Dont_Know_Benchmarking_Abstention_in_CVPR_2026_paper.html)
- Venue: the arXiv page lists none, but a CVPR 2026 open-access entry exists.
- Data: 1,636 abstention cases, each paired with an OpenEQA instance.
- Five categories: actionability limitation, referential underspecification, preference dependence, information unavailability, false presupposition.
- In a pilot of 500 human queries, 32.4% had missing or underspecified context.
- Results: best frontier model 42.79% abstention recall vs humans 91.17%. Scaling, prompting and reasoning help only marginally, and fine-tuned models overfit to textual cues.
- It does not test exploration or clarification as remedies.

**"Seeing Isn't Knowing: Do VLMs Know When Not to Answer Spatial Questions (and Why)?"** **[verified]** — [arXiv 2605.30557](https://arxiv.org/html/2605.30557)
- Authors: Zhang, Wang, Lin, Bitton, Szpektor, Bansal (UNC / Google Research); arXiv v2 Oct 2026.
- Setup:
  - Two uncertainty sources: **occlusion** (targets under 5% visible should get "Cannot determine") and **perspective ambiguity** (projected 2D size conflicts with 3D size).
  - Scenes: 240 Holodeck/AI2-THOR scenes. Labels come from 3D geometry, not annotators.
  - Size: 1,222 occlusion units / 5,928 QA pairs; 22% unanswerable base rate in the occlusion set.
- Abstention results:
  - GPT-5-mini: 66.2% on answerable but 8.4% on unanswerable (abstention precision 62.9, recall 8.4).
  - GPT-4o: 43.7% answerable, 63.6% unanswerable.
  - Structured prompting raises GPT-5-mini's unanswerable accuracy to 30.4 but drops answerable to 54.7.
  - LoRA fine-tuning mostly shifts predictions toward abstention rather than toward correct 3D answers.
  - No model exceeds 55% on both abstention precision and recall.
- Other findings:
  - Adding a second viewpoint raises 3D-consistent predictions from 25 to 51. Depth given as text or as a depth map helps much less.
  - Probes show the projected 2D relation is easily decodable from model internals, while the physical 3D relation is barely decodable.
- Conclusion: model behavior "does not track the reliability of visual evidence."

**RoboAbstention / "The Yes-Man Syndrome" (arXiv May 2026)** **[verified snippet]** — [arXiv 2605.20544](https://arxiv.org/html/2605.20544v1)
- It benchmarks abstention in embodied robotic agents without manual annotation, as a contrast to AbstainEQA.
- Abstention rates vary from roughly 9% to 39% across models.

**OpenEQA (Majumdar et al., CVPR 2024)** **[prior knowledge; numbers uncertain]** — [project](https://open-eqa.github.io/), [paper](https://openaccess.thecvf.com/content/CVPR2024/html/Majumdar_OpenEQA_Embodied_Question_Answering_in_the_Era_of_Foundation_Models_CVPR_2024_paper.html)
- Over 1,600 human-written questions across episodic-memory (EM-EQA) and active (A-EQA) settings, scored by an LLM-Match judge.
- The best VLM (GPT-4V) scored roughly 48.5 against human roughly 86.8 **[uncertain]**.
- There is no unanswerable category; AbstainEQA was built on top of it to add one.

**ScanQA (Azuma et al., CVPR 2022)** and **SQA3D (Ma et al., ICLR 2023)** **[prior knowledge]** — [arXiv 2112.10482](https://arxiv.org/abs/2112.10482), [arXiv 2210.07474](https://arxiv.org/abs/2210.07474)
- Questions are built from full reconstructed ScanNet scans and annotations, so everything is observable and answerable by construction. I found no published abstention split for them. **[verified absence via search; not exhaustive]**

**Explore until Confident (Ren et al., RSS 2024)** **[prior knowledge for mechanism; verified existence]** — [arXiv 2403.15941](https://arxiv.org/html/2403.15941)
- It builds a semantic map of VLM-predicted question relevance to guide frontier exploration.
- It uses multi-step **conformal prediction** to calibrate VLM answer confidence and decide when to stop exploring. This is a principled "answer vs. keep looking" rule.

**KnowNo (Ren et al., CoRL 2023)** **[prior knowledge]** — [arXiv 2307.01928](https://arxiv.org/abs/2307.01928)
- Conformal prediction over LLM planner options. When the prediction set is not a singleton, the robot asks for help: abstention with coverage guarantees.

**3D-Mem (CVPR 2025)** **[verified]** — [arXiv 2411.17735](https://arxiv.org/abs/2411.17735)
- It models unexplored regions as "frontier snapshots" from occupancy maps. The VLM explicitly chooses between answering and exploring.

**GraphEQA (Saxena et al.)** **[prior knowledge; venue uncertain]** — [arXiv 2412.14480](https://arxiv.org/abs/2412.14480)
- Uses a real-time 3D metric-semantic scene graph (Hydra-based) plus task-relevant images as VLM memory for EQA with frontier exploration.

**Active perception and next-best-view**
- **PhysVLM-AVR (NeurIPS 2025):** "Active Visual Reasoning," where the agent picks actions that reduce question-specific uncertainty instead of observing passively. **[verified snippet]** — [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/file/05e76d29b99b14f1c63fce1a93b4d4ec-Paper-Conference.pdf)
- **AP-VLM ("Scene Exploration by Vision-Language Models"):** a VLM picks the next viewpoint of a manipulator via an annotated 3D virtual grid to answer queries about occluded objects. **[verified snippet]** — [arXiv 2409.17641](https://arxiv.org/html/2409.17641)
- **Survey:** "Active Visual Perception: Opportunities and Challenges." **[verified existence]** — [arXiv 2512.03687](https://arxiv.org/pdf/2512.03687)
- **Bajpai et al.:** "Uncertainty-informed active perception for open vocabulary object goal navigation," ECMR 2025. Cited in that survey; **[not verified directly]**.

**Explicit uncertainty in grounding outputs**
- **RoboMAP:** heatmaps instead of points. — [arXiv 2510.10912](https://arxiv.org/abs/2510.10912)
- **SAM 3:** presence head that separates "is the concept present" from localization. — [arXiv 2511.16719](https://arxiv.org/abs/2511.16719v1)

**2D abstention benchmarks (for metric design)** **[verified snippet]**
- **TUBench:** 2,354 questions, 1,151 of them unanswerable. — [arXiv 2410.04107](https://arxiv.org/html/2410.04107v1)
- **UNK-VQA:** perturbs answerable questions so unanswerables stay in-distribution. — [arXiv 2310.10942](https://arxiv.org/pdf/2310.10942)
- **MoHoBench:** about 800k unanswerable visual questions. — [arXiv 2507.21503](https://arxiv.org/pdf/2507.21503)
- **AbstentionBench:** reasoning LLMs fail on unanswerable questions. — [arXiv 2506.09038](https://arxiv.org/pdf/2506.09038)

### Inferences
- **The geometric pipeline is a natural abstention source.** An occupancy grid with unknown/shadow cells can produce a three-way answer: a definite count, a lower bound (cells known free), or "cannot tell" (when the fraction of unknown cells in the candidate region exceeds a threshold).
  - VLM-only pipelines are shown to lack this: abstention does not track occlusion level in "Seeing Isn't Knowing."
  - This framing aligns with the AbstainEQA category "information unavailability."
- **Suggested evaluation protocol, borrowed from the above:**
  - (a) Report answerable and unanswerable accuracy separately, plus abstention precision and recall, as in "Seeing Isn't Knowing."
  - (b) Generate unanswerable cases from geometry, e.g., by masking LiDAR returns or choosing viewpoints where the target region is shadowed. This mirrors their geometry-derived labels.
  - (c) Optionally report risk-coverage or selective accuracy.
  - (d) Treat "move and look again" (next-best-view) as the remedy. Explore-until-Confident and 3D-Mem are precedents; "Seeing Isn't Knowing" shows a second view roughly doubles 3D-consistent answers.
- **A "nothing fits" query has two distinct negatives that should be scored separately:**
  - *Known* zero: the region is observed free but too small, or observed occupied.
  - *Unknown*: the region is unobserved or shadowed.
  - Conflating them is exactly the failure mode the abstention literature criticizes.
- **The STaR / NaVQA connection:** the STaR abstract shows no abstention handling, so evaluating STaR-like memory under unanswerable or occluded queries would be novel. This is **unverified against the full STaR paper**.

### Gaps
- I found no 3D/embodied benchmark that scores free-space or placement queries with an "unknown" or abstain label, and no outdoor/LiDAR abstention benchmark.
- I could not confirm whether NaVQA (STaR) includes unanswerable questions; the STaR abstract is silent on it.
- OpenEQA headline numbers were not re-verified this session.
- I found no work calibrating RoboPoint / Molmo point confidence (e.g., token log-probabilities) for abstention.
