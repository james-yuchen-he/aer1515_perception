# Robotic Object Placement (Geometric, Learned, Language-Conditioned) and 3D Bin Packing / Palletizing

Scope note: these notes come from about 20 web searches and page fetches made on 2026-11-19. Items marked **[PK]** come from prior knowledge. I did not re-open their primary pages in this session, so check the venue, numbers and link before citing them. Items marked **[snippet]** were confirmed only from search-result snippets or an abstract, not from the full paper. arXiv IDs with a 26xx prefix (2026 preprints) are plausible for today's date, but none of them has been peer-reviewed yet.

Project context: a VLM points at free space, SAM segments the support surface, a plane is fitted to LiDAR points, an occupancy grid is built, and box footprints are packed greedily to count how many more boxes fit. Evaluation is in Blender with exact ground truth. Each section ends with inferences that map the literature onto this pipeline.

---

## Q1. Classical and geometric placement: support surfaces, stable placement, placement sampling in TAMP, collision checking

### Takeaway
Classical placement treats "where can it go" as sampling a pose on an extracted support surface and then accepting it with geometric predicates: support or stability, no collision, and kinematic feasibility. The learning-based classics (Jiang & Saxena 2012, UOP-Net 2024) learn a scoring function or a stable-plane predictor from point clouds. A metric "does it fit" check is built into these pipelines as a hard predicate, which is unlike most modern VLM methods (see Q2).

### Cited Findings
**Jiang, Lim, Zheng & Saxena, "Learning to Place New Objects in a Scene" (IJRR 2012, vol. 31(9); earlier ICRA 2012 version)**
- Treats placement as supervised learning over the point clouds of both the object and the placing area. The output is a preferred placing area plus a 3D location and orientation. It handles noisy, incomplete point clouds and considers stacking multiple objects. Reported results: 98% stable placement for known objects, 82% for new objects in new areas, and 92% of placements in the object's "preferred" placements — [arXiv 1202.1694](https://arxiv.org/abs/1202.1694); [PDF](https://ai.stanford.edu/~asaxena/papers/learning_to_place_new_objects.pdf)
- Follow-up: Jiang & Saxena, "Hallucinating Humans for Learning Robotic Placement of Objects" (Experimental Robotics / ISER, 2013), which adds human-usage context to placement preference — [Springer](https://www.springerprofessional.de/en/hallucinating-humans-for-learning-robotic-placement-of-objects/1989518)

**Placement samplers in task-and-motion planning (TAMP)**
- PDDLStream (Garrett, Lozano-Pérez, Kaelbling; ICAPS 2020 [PK for venue]) connects symbolic planners to black-box samplers called "streams". In its first example domain a PR2 tightly packs blocks into a region, and a `poses` stream "randomly samples an infinite sequence of stable placements" from a surface — [arXiv 1802.08705](https://arxiv.org/pdf/1802.08705); code: [github.com/caelan/pddlstream](https://github.com/caelan/pddlstream)
- The canonical form is a `sample-placement(surf, obj) → pose` stream that certifies `isStable(pose, surf, obj)`, and a stream fails if it cannot satisfy its certificate — [Systematic study of LLMs for TAMP with PDDLStream, arXiv 2510.00182](https://arxiv.org/pdf/2510.00182)
- COAST (2024) gives the "does it fit" case directly: if a shelf is too small to support a placement pose for an apple, the certified fact is simply not returned — [arXiv 2405.08572](https://arxiv.org/pdf/2405.08572)
- In the standard PDDLStream/pybullet-planning implementation, stable placements are sampled by drawing a random yaw and a random (x, y) inside the support surface's AABB/polygon, setting z so the object's bottom touches the surface top, then checking containment and collisions. **[PK — I did not verify the exact function in the repo this session]**

**Stable placement from partial point clouds**
- UOP-Net (Noh et al., RA-L / IROS 2024): "Learning to Place Unseen Objects Stably using a Large-scale Simulation". It predicts the most stable resting plane of an unseen object from a single-view partial point cloud. The motivation is that conventional stable placement needs full 3D models and analytical calculation. It is trained only on the synthetic UOP-Sim dataset (17.4K objects, 69K annotations) — [arXiv 2303.08387](https://arxiv.org/abs/2303.08387); [code](https://github.com/gist-ailab/uop-net)
- A robust placeability metric (2025) scores grasp-place pairs from noisy object point clouds for stability, graspability and clearance, and outperforms UOP-Net on complex geometry. It also notes that UOP-Net assumes planar, tabletop-like supports and does not place near edges — [arXiv 2510.14584](https://arxiv.org/pdf/2510.14584) **[snippet]**
- FlipToSee (2026) is a "probabilistic stable placement prior for active visual exploration via regrasping" — [arXiv 2609.20078](https://arxiv.org/pdf/2609.20078) **[title only; not read]**

**Collision checking in placement pipelines**
- StructDiffusion checks physical validity by running simulation after each object is placed and testing collisions with approximate convex decompositions. It also trains a learned collision discriminator to filter diffusion samples — [arXiv 2211.04604](https://arxiv.org/abs/2211.04604)
- Dream2Real (ICRA 2024) builds collision meshes from the reconstructed scene so it can skip infeasible candidate arrangements, then runs IK and RRT-Connect for execution — [arXiv 2312.04533](https://arxiv.org/pdf/2312.04533)
- In AnyPlace's simulation, cuRobo provides collision-free motion and rejection sampling runs over 100 AnyGrasp grasps. The real-world runs use no motion planner and no runtime collision or fit check on predicted poses — [arXiv 2502.04531v2](https://arxiv.org/html/2502.04531v2)

### Inferences
- The project's chain (plane fit → occupancy grid → footprint test) is a direct descendant of the TAMP "support surface + containment + collision" predicate. It is the geometric fit check that modern VLM placement methods mostly leave out. Framing the project as "semantic proposal (VLM) + classical certificate (geometry)" gives it a clean place in the literature.
- Sampling a random (x, y, yaw) on the surface polygon and testing containment and collision is the textbook baseline that a greedy grid packer can be compared against.

### Gaps
- I did not find a survey that specifically reviews support-surface extraction (RANSAC planes, shelf segmentation) for placement. The classical plane-segmentation literature (e.g., RANSAC in PCL) is standard but was not searched here.
- I did not verify the exact implementation of the pybullet-planning placement sampler.

---

## Q2. Learned and language-conditioned placement: inputs, outputs, metrics, and whether they verify metric fit

### Takeaway
Learned placement has moved from top-down pixel-action policies (Transporter, CLIPort, Form2Fit, 2019–2021), through object-centric goal-pose generators (StructFormer, StructDiffusion, RPDiff, 2022–2023), to VLM-driven "point at free space then refine" pipelines (RoboPoint, Seeing the Unseen, Open6DOR/SoFar, AnyPlace, RoboRefer, PlaceIt3D, FirePlace, 2024–2026). Almost all of them are scored by task success rate or by whether a predicted 2D point or mask falls in an annotated region. Few verify metric fit explicitly, and none I found answers "how many more objects fit". The closest are FirePlace (geometric constraints on convex hulls of surfaces), StructDiffusion (collision discriminator plus physics check) and PlaceIt3D (an evaluation that checks physical and geometric validity).

### Cited Findings
**Top-down pixel-action methods (foundational)**
- Transporter Networks (Zeng et al., CoRL 2020). Input is an orthographic top-down RGB-D heightmap. The output is a pick pixel and a place pixel plus rotation (SE(2), extended to SE(3)), computed by cross-correlating features around the pick crop with the scene. Success is task completion on the Ravens benchmark. There is no explicit geometric fit check: the fit is implicit in demonstrations — [arXiv 2010.14406](https://arxiv.org/abs/2010.14406) **[PK]**
- CLIPort (Shridhar, Manuelli, Fox; CoRL 2021) adds language conditioning to Transporter, using CLIP semantic features and Transporter spatial features to produce pick/place affordance heatmaps. Metric is task success in Ravens-derived tasks — [arXiv 2109.12098](https://arxiv.org/abs/2109.12098) **[PK]**
- Form2Fit (Zakka et al., ICRA 2020) learns kit assembly by matching object and target-cavity shape descriptors on heightmaps, with self-supervision from disassembly. The fit is learned from shape correspondence, not computed — [arXiv 1910.13675](https://arxiv.org/abs/1910.13675) **[PK]**

**Object-centric goal-pose generators**
- StructFormer (Liu, Paxton, Hermans, Fox; ICRA 2022) is a transformer over partial object point clouds plus language that autoregressively predicts goal poses for semantic structures such as lines, circles and table settings — [arXiv 2110.10189](https://arxiv.org/abs/2110.10189) **[PK]**
- StructDiffusion (Liu, Du, Hermans, Chernova, Paxton; RSS 2023) is an object-centric transformer plus diffusion over goal poses, with a learned collision discriminator. It works from partial-view point clouds of unseen objects and reports +16% average success over StructFormer — [arXiv 2211.04604](https://arxiv.org/abs/2211.04604); [NVIDIA page](https://research.nvidia.com/publication/2023-07_structdiffusion-language-guided-creation-physically-valid-structures-using)
- RPDiff, "Shelving, Stacking, Hanging: Relational Pose Diffusion for Multi-modal Rearrangement" (Simeonov et al., CoRL 2023), does diffusion over relative object-to-scene poses with local cropping and a learned success classifier — [arXiv 2307.04751](https://arxiv.org/abs/2307.04751) **[PK; AnyPlace confirms that RPDiff uses fixed-size cropping and a learned classifier]**

**VLM / "where to place" affordance (2024–2026 emphasis)**
- **Seeing the Unseen** (Ramrakhya et al., CVPR 2024) defines Semantic Placement: given an image and an object name, predict a mask of where that object could plausibly go. Data comes from removing objects by inpainting, giving about 1.3M images over 9 categories. The model is CLIP-UNet, used for Stretch-robot tidying in Habitat. The output is a semantic mask with no metric size check — [arXiv 2401.07770](https://arxiv.org/abs/2401.07770); [CVF](https://openaccess.thecvf.com/content/CVPR2024/html/Ramrakhya_Seeing_the_Unseen_Visual_Common_Sense_for_Semantic_Placement_CVPR_2024_paper.html); [project](https://ram81.github.io/projects/seeing-unseen)
- **RoboPoint** (Yuan et al., CoRL 2024 [PK for venue]) is a VLM that outputs 2D points for spatial affordances, including vacant space. It introduced **Where2Place**: 100 real cluttered images, each with a relational free-space sentence and a target mask, scored by whether predicted points land in the mask. It reports outperforming GPT-4o, LLaVA-NeXT, Qwen-VL and SpatialVLM — [arXiv 2406.10721](https://arxiv.org/abs/2406.10721); [dataset](https://huggingface.co/datasets/wentao-yuan/where2place). PlaceIt3D notes that RoboPoint works in 2D and lifts to 3D with depth — [arXiv 2505.05288](https://arxiv.org/abs/2505.05288)
- **RoboSpatial** (Song et al., arXiv 2411.16537; CVPR 2025 [PK for venue]) poses placement as point prediction ("where in free space can the object go") and adds an object-fits ("compatibility") question type — [arXiv 2411.16537](https://arxiv.org/html/2411.16537v5) **[snippet]**
- **RoboRefer** (NeurIPS 2025): the RefSpatial dataset has about 2.5M samples, 20M QA pairs, 31 spatial relations and reasoning chains up to 5 steps. RefSpatial-Bench has a 100-sample *placement* split in which the model predicts a 2D point in the desired free space. The RFT model reports +17.4 points average accuracy over Gemini-2.5-Pro on RefSpatial-Bench — [arXiv 2506.04308](https://arxiv.org/abs/2506.04308v4); [bench](https://huggingface.co/datasets/BAAI/RefSpatial-Bench/blob/refs%2Fpr%2F2/README.md). RoboBrain 2.0 also reports Where2Place for placement prediction — [arXiv 2507.02029](https://arxiv.org/pdf/2507.02029)
- Point-It-Out (2025) lists Where2Place (231 points) under "Vacant Space Placement" in a multi-stage embodied grounding benchmark — [arXiv 2509.25794](https://arxiv.org/html/2509.25794v1) **[snippet]**
- **Open6DOR** (Ding et al., IROS 2024 [PK]) is an open-instruction 6-DoF rearrangement benchmark covering position and orientation. **SoFar** (NeurIPS 2025) adds "semantic orientation", meaning object directions described in language, and reports 48.7% zero-shot on Open6DOR and 74.9% on SIMPLER-Env. It also introduces Open6DOR V2 with an execution track in robosuite — [arXiv 2502.13143](https://arxiv.org/abs/2502.13143); [NeurIPS](https://papers.nips.cc/paper_files/paper/2025/hash/6ea83df350753236215cbf2fe9716eca-Abstract-Conference.html). A 2026 closed-loop VLM-agent paper reports that Open6DOR V2 has position, rotation and 6D tracks with 4,389 tasks — [arXiv 2604.09781](https://arxiv.org/pdf/2604.09781) **[snippet]**
- **AnyPlace** (Zhao et al., CoRL 2025, PMLR v305) has two stages:
  - **Inputs.** A language task, one eye-in-hand RGB-D image, and point clouds. **Molmo** points to the target object and to candidate placement locations, **SAM-2** segments the target, and a local crop of the base-object cloud is taken around each VLM point (1024 points each, normalized to the unit cube).
  - **Outputs and model.** A set of SE(3) relative transforms, produced by a transformer encoder with a diffusion decoder (about 4.28M parameters).
  - **Training data.** Fully synthetic: 1,489 Blender-procedural objects, with stable poses computed in IsaacSim, giving 5,370 placement poses.
  - **Metrics.** Success rate (correct location and stable after release), coverage of placement modes, and precision (translation/angle error to the nearest viable GT pose).
  - **Results.** In simulation: vial insertion 92.7% vs RPDiff 16.5%; cup hang 94.8%. Real robot averages about 76% over 3 tasks, plus 16 zero-shot real tasks.
  - **Fit checking and limits.** There is no explicit runtime collision or fit check in real-world runs. The authors say accuracy depends on point-cloud quality and that the low-level model is not language-conditioned — [arXiv 2502.04531v2](https://arxiv.org/html/2502.04531v2); [PMLR](https://proceedings.mlr.press/v305/zhao25b.html); [project](https://any-place.github.io)
- **PlaceIt3D** (Abdelreheem et al., ICCV 2025; Niantic/KAUST/UCL) takes a ScanNet point cloud, a 3D asset (PartObjaverse-Tiny) and a text prompt, and must output a valid placement. The benchmark has about 3,500 eval examples (3,300 in v1), with an evaluation that accounts for one-to-many valid placements and physical/geometric validity. There are about 100K training examples, and the baseline is PlaceWizard, a 3D LLM. Listed challenges: ambiguity, precise geometric and physical reasoning, and noisy point clouds — [arXiv 2505.05288](https://arxiv.org/abs/2505.05288); [ICCV](https://openaccess.thecvf.com/content/ICCV2025/html/Abdelreheem_PlaceIt3D_Language-Guided_Object_Placement_in_Real_3D_Scenes_ICCV_2025_paper.html) **[snippet for numbers]**
- **FirePlace** (Huang et al., CVPR 2025; Stanford/Google DeepMind) has an MLLM propose geometric constraints, resolves scene references by "Batched Visual Selection", extracts convex hulls of interaction surfaces (not bounding boxes, which matters for shelves), solves the constraints, then has the MLLM prune candidates for common sense. Each placement takes 30 s to 2 min on CPU. Failure modes include overlaps with existing objects and a book floating over a table edge — [arXiv 2503.04919](https://arxiv.org/abs/2503.04919); [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Huang_FirePlace_Geometric_Refinements_of_LLM_Common_Sense_Reasoning_for_3D_CVPR_2025_paper.html); [project](https://fireplace3d.github.io)
- **Dream2Real** (Kapelyukh et al., ICRA 2024 [PK for authors]) builds a 3D scene representation, renders candidate arrangements, has a VLM score the renders against the instruction, and gives zero-shot 6-DoF rearrangement with collision-mesh pruning — [arXiv 2312.04533](https://arxiv.org/abs/2312.04533)
- LayoutVLM (arXiv 2412.02193) uses VLM semantics plus differentiable optimization for physically plausible 3D layouts. It is adjacent work from graphics, not robot placement — [arXiv 2412.02193](https://arxiv.org/html/2412.02193v1)

### Inferences
- **What counts as success differs a lot across benchmarks.** The 2D pointing benchmarks (Where2Place, RefSpatial-Bench placement) count a hit if the point is inside a human-drawn mask. They do not ask whether an object of size W×D fits at that point. This is exactly the gap the project's occupancy-grid packing step fills.
- AnyPlace's architecture (Molmo pointing → SAM-2 → local point-cloud crop → geometric pose model) is the closest published analogue to the project's front end (VLM point → SAM → LiDAR plane). The project differs in replacing the learned pose model with an explicit geometric fit plus a count. AnyPlace is the natural "related work" anchor.
- FirePlace and PlaceIt3D show the 2025 trend toward "LLM/VLM semantics + explicit geometry" hybrids. Even these place a *single* asset and do not estimate remaining capacity.

### Gaps
- I did not find any learned or VLM placement benchmark that measures *metric capacity* ("how many more N×M boxes fit"). I found no source for such a task. This looks like a genuine gap, but my search was not exhaustive.
- I did not confirm RoboRefer's or RoboBrain's numeric Where2Place scores, or Molmo's own Where2Place results.
- The exact venues of RoboPoint (CoRL 2024), RoboSpatial (CVPR 2025) and Open6DOR (IROS 2024) are from prior knowledge.

---

## Q3. 3D bin packing and palletizing: algorithms, free-space perception (heightmaps), and what is assumed known

### Takeaway
Nearly every robotic packing system represents the container as a **top-down heightmap**, rendered from a depth camera in real deployments or computed exactly in simulation. They choose placements from candidate positions such as corner points, empty maximal spaces (EMS) or event points, using a heuristic, DRL (Zhao AAAI'21, PCT ICLR'22, GOPT RA-L'24) or search (Deliberate PCT 2025). Item dimensions, or full item meshes for irregular packing, are almost always **assumed known** when each item arrives. Perception of *item size* under partial observability is handled only in a few systems papers (Wang & Hauser, Polimi 2025–26).

### Cited Findings
**Wang & Hauser (UIUC)**
- "Stable Bin Packing of Non-convex 3D Objects with a Robot Manipulator" (ICRA 2019; DOI 10.1109/ICRA.2019.8794049) adds stability and manipulation-feasibility constraints to the usual non-overlap and containment constraints. It proposes **Heightmap-Minimization (HM)**, which minimizes the volume increase of the pile as seen from the loading direction, and uses heightmaps to accelerate search. It was evaluated in a physics simulator on scanned real items, where HM finds more placements than prior heuristics — [arXiv 1812.04093](https://arxiv.org/abs/1812.04093); [PDF](https://motion.cs.illinois.edu/papers/ICRA2019-Wang-BinPacking.pdf)
- "Dense Robot Packing of Irregular and Novel 3D Objects" (IEEE T-RO 2021; DOI 10.1109/TRO.2021.3097261). The system dynamically acquires 3D shape models of novel items and includes "robustness measures" for real-world uncertainty, correcting errors during packing. Reported success: about 98% packing 5 random items (out of 12 household items) into shipping boxes, rising to about 100% with dynamic 3D shape acquisition. It can also choose the smallest feasible box from a set — [project page](https://motion.cs.illinois.edu/packing/index.html); [preprint](http://motion.cs.illinois.edu/papers/ICRA2021-Wang-DenseRobotPacking-preprint.pdf)
- "Robot Packing with Known Items and Nondeterministic Arrival Order" (RSS 2019, Best Paper nominee; T-ASE 2020) — [project page](https://motion.cs.illinois.edu/packing/index.html)

**DRL online 3D-BPP (Zhao, Xu et al., NUDT/Shenzhen line)**
- Zhao et al., "Online 3D Bin Packing with Constrained Deep Reinforcement Learning" (AAAI 2021):
  - State: a discretized top-down heightmap of the bin plus the current item's dimensions.
  - Action: a placement cell.
  - Constraints: a learned feasibility (stability) mask predictor restricts actions.
  - Benchmarks: RS, CUT-1 and CUT-2 sequences of known-size cuboids.

  — [arXiv 2006.14978](https://arxiv.org/abs/2006.14978) **[PK for details; link confirmed in search]**
- "Learning Practically Feasible Policies for Online 3D Bin Packing" (Zhao, Zhu, Xu, Huang, Xu; Science China Information Sciences, arXiv v3 2023) adds online stability analysis via a "stacking tree" (O(N log N)), decoupled per-dimension placement for high-resolution discretization, and a far-to-near reward that eases arm collision avoidance — [arXiv 2108.13680](https://arxiv.org/abs/2108.13680)
- **Packing Configuration Trees (PCT)** (Zhao, Yu, Xu; ICLR 2022) represent the packing state as a tree of placed items plus candidate leaf positions, scored by a graph-attention DRL policy. Described as "the first learning-based method that successfully solves online 3D-BPP with continuous solution space" — [OpenReview](https://openreview.net/forum?id=bfuGjlCwAq) **[PK for link]**
- **"Deliberate Planning of 3D Bin Packing on Packing Configuration Trees"** (Zhao, Xu, Yu, Hu, Zhu, Xu; arXiv 2504.04421, v. Sep 2025) adds recursive sub-tree decomposition, spatial ensembling and a unified framework for lookahead, buffering and offline variants. A real robot on unprotected pallets runs at **10 s per box, 19 boxes per pallet on average, 57.4% space utilization** for large boxes. A 2026 reference list cites an IJRR 45(8):1195–1216 version **[unverified]** — [arXiv 2504.04421](https://arxiv.org/abs/2504.04421)
- "Learning Physically Realizable Skills for Online Packing of General 3D Shapes" (Zhao, Pan, Yu, Xu; ACM TOG 2023) covers irregular shapes with partial observation of the sequence. Candidate-action generation shrinks the RL action space, and the method reports at least 12.8% better packing utility than the best baseline — [arXiv 2212.02094](https://arxiv.org/abs/2212.02094); [code](https://github.com/alexfrom0815/IR-BPP)

**Other 2022–2026 packing**
- Packing and unpacking synergies (Song et al., CoRL 2022) use a heightmap state and learn to unpack misplaced items and repack them — [PMLR v205](https://proceedings.mlr.press/v205/song23a/song23a.pdf) **[snippet]**
- **GOPT** (RA-L 2024) is a transformer DRL method that generalizes across bin sizes. The bin state is a heightmap and candidate placements come from corner points. The authors note that "the heightmap can be derived from the visual observation captured by a camera" in real deployments — [arXiv 2409.05344](https://arxiv.org/pdf/2409.05344)
- Stable rearrangement planning for online 3D-BPP (2025) combines fast stability validation with tree search and lets the robot rearrange already-placed items. It beats unpack-and-repack, with a real-robot cuboid demo — [arXiv 2507.09123](https://web3.arxiv.org/pdf/2507.09123) **[snippet]**
- Diffusion-RL online 3D-BPP (2026) uses a heightmap state with a diffusion actor and reports more packed items on RS, CUT-1 and CUT-2 than prior DRL — [arXiv 2604.10953](https://arxiv.org/abs/2604.10953) **[snippet; preprint]**
- Lookahead parcels with MCTS (Fang et al., 2026) — [arXiv 2601.02649](https://arxiv.org/pdf/2601.02649v1) **[snippet]**; "Operationally Guided Placement-Aware Learning for Industrial Online 3D Bin Packing" (2026) — [arXiv 2607.28257](https://arxiv.org/pdf/2607.28257) **[title only]**

**Palletizing (mixed-case)**
- "Efficient RL of Task Planners for Robotic Palletization through Iterative Action Masking Learning" (2024) learns the action mask, checks stability offline in a physics engine, and is deployed on a real palletizer — [arXiv 2404.04772](https://arxiv.org/abs/2404.04772)
- "Physics-Aware Robotic Palletization with Online Masking Inference" (ICRA 2025, Berkeley) adds box density and rigidity to stability, infers the mask online, and is deployed on a real palletizer — [arXiv 2502.13443](https://arxiv.org/abs/2502.13443); [code](https://github.com/tianqi-zh/palletization)
- Commercial mixed-case palletizing (Photoneo + Jacobi Robotics) uses real-time 3D dimensioning of unknown random boxes plus placement verification. These are vendor case studies, not peer-reviewed — [Photoneo/Jacobi](https://www.photoneo.com/jacobi-robotics-partnership-mixed-case-palletizing/); [Rebl case](https://www.photoneo.com/intelligent-palletizing-rebl-industries/)
- Academic work on perceiving unknown box sizes is mostly on the *depalletizing* side, e.g., estimating box size and pose from sparse depth for heterogeneous pallets (Sensors 2025, DOI 10.3390/s25041137) — [PMC11858875](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11858875/)

**Perceiving items and space with low-cost sensing; LLM/VLM packing**
- Preziosa et al. (IFAC 2025) argue that estimating object dimensions and bounding volumes is enough for packing and that full reconstruction is often unnecessary — [PDF](https://re.public.polimi.it/retrieve/b00bd43e-0365-4193-bfcb-8828af6ad792/ROBOTICS_Preziosa_et_al_2025_1.pdf) **[snippet]**
- "Low-Resolution Perception for Robotic Packing" (Preziosa et al., accepted IFAC World Congress 2026) uses low-resolution next-best-view and a per-object stability estimate. It contrasts itself with prior work that assumes known object properties — [arXiv 2608.25874](https://arxiv.org/abs/2608.25874)
- An online packing system measures item dimensions with RGB-D while the arm holds the item over a sensor (Sensors 2020) — [MDPI](https://www.mdpi.com/1424-8220/20/16/4448/htm) **[snippet]**
- LLM-Pack / iPack (2025) uses a VLM to list groceries and an LLM to order packing, with no explicit free-space geometry — [arXiv 2503.08445](https://arxiv.org/abs/2503.08445v1)
- PackLab (2026) is a framework for training and evaluating MLLMs as closed-loop bin-packing policies on a real cell (RealSense RGB + Photoneo depth) — [arXiv 2609.23784](https://arxiv.org/pdf/2609.23784) **[snippet; preprint]**

### Inferences
- The **heightmap is the universal free-space representation** in packing. Deriving it from a camera is often *asserted* (GOPT) rather than evaluated. The project's LiDAR plane fit plus occupancy grid is a 2D/2.5D special case: an occupancy grid is a binary heightmap at the surface plane. Moving to a full heightmap would allow stacking.
- Packing papers report **space utilization** (%) or **number of packed items** for a known item sequence. The project reports "additional boxes that fit" against ground truth, which is closest to "number of packed items". Using packing-literature metrics (utilization %, count error) would make results comparable.
- Greedy footprint packing on the grid corresponds to classic constructive heuristics such as bottom-left-fill or corner-point placement, which these DRL papers use as baselines. Stating that the count is a *greedy lower bound* on capacity (not the optimum) is the honest framing, since 2D packing is NP-hard [PK].

### Gaps
- I could not open the full Wang & Hauser T-RO 2021 paper to confirm how the container heightmap is sensed (depth camera vs. tracking placed items) or the packing-density numbers.
- No source I found gives a peer-reviewed real-robot evaluation of *heightmap perception error* and its effect on packing utilization.
- The IJRR version of Deliberate-PCT is unverified.

---

## Q4. What is solved vs. open (unknown sizes, partial observability, clutter, language targets)

### Takeaway
Treated as largely solved: picking a stable, collision-free placement for **known** objects on **known or cleanly segmented** surfaces, and high-utilization online packing of **known-size cuboids** in simulation (with real palletizer deployments as of 2024–2025). Still open, according to the authors' own stated limitations: placement under noisy or partial point clouds; unknown item sizes; reasoning across many valid placements at once; language-specified targets that require metric reasoning; and closing the loop between semantic "where" (VLMs) and geometric "does it fit and how many" (packing).

### Cited Findings
- **Partial observability / noisy point clouds.** AnyPlace lists point-cloud quality as a failure source (sparse rack, noisy hole boundary, incomplete battery cloud) — [arXiv 2502.04531v2](https://arxiv.org/html/2502.04531v2). PlaceIt3D names "robustness to noisy point clouds" as a core challenge — [arXiv 2505.05288](https://arxiv.org/abs/2505.05288). UOP-Net exists because classical stable placement needs full models — [arXiv 2303.08387](https://arxiv.org/abs/2303.08387)
- **Unknown item sizes.** Low-resolution packing work contrasts itself with prior methods that assume known object properties — [arXiv 2608.25874](https://arxiv.org/abs/2608.25874). Wang & Hauser's success went from about 98% to 100% only after adding dynamic shape acquisition — [UIUC packing](https://motion.cs.illinois.edu/packing/index.html). Industrial mixed-case palletizing names unknown random box sizes as the core perception challenge (vendor source) — [Photoneo Rebl](https://www.photoneo.com/intelligent-palletizing-rebl-industries/)
- **Many valid placements.** PlaceIt3D built its evaluation around one-to-many valid placements — [arXiv 2505.05288](https://arxiv.org/abs/2505.05288). AnyPlace introduced a coverage metric for the same reason — [arXiv 2502.04531v2](https://arxiv.org/html/2502.04531v2)
- **Geometric precision with LLM/VLM placement.** FirePlace still fails with overlaps and floating objects despite explicit geometry — [CVPR 2025 supp.](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Huang_FirePlace_Geometric_Refinements_CVPR_2025_supplemental.pdf) **[snippet]**. SoFar reaches only 48.7% zero-shot on Open6DOR — [arXiv 2502.13143](https://arxiv.org/abs/2502.13143)
- **Physics of stacks.** Even box palletizing still adds new stability terms such as density and rigidity — [arXiv 2502.13443](https://arxiv.org/abs/2502.13443). Rearranging already-packed items is an active 2025 topic — [arXiv 2507.09123](https://web3.arxiv.org/pdf/2507.09123)
- **Language + packing.** LLM-Pack says grocery packing "has remained largely untouched" in robotics compared to bin picking — [arXiv 2503.08445](https://arxiv.org/abs/2503.08445v1). MLLM packing benchmarks only appeared in 2026 (PackLab) — [arXiv 2609.23784](https://arxiv.org/pdf/2609.23784)

### Inferences
- The project sits right on an open seam: **VLM free-space pointing (semantic, 2D, unchecked) + packing-style capacity estimation (metric, assumes known geometry)**. A Blender benchmark with exact GT counts measures something that existing benchmarks do not: Where2Place and RefSpatial count mask hits, and the packing benchmarks assume a perfect heightmap.
- Expected error sources by analogy with the literature:
  - VLM point lands off the intended surface (RoboPoint/RefSpatial-style failure).
  - SAM mask leaks or under-segments (analogous to AnyPlace's segmentation dependence).
  - Plane-fit or LiDAR sparsity errors (UOP-Net, AnyPlace noise).
  - Grid discretization and greedy suboptimality, which give an undercount relative to the optimal packing (bin-packing literature).
- Reporting these error sources separately would follow the stated limitations above.

### Gaps
- I found no benchmark or paper that evaluates **perception-driven remaining-capacity estimation** (counting how many more items of a given size fit on a shelf or pallet) with ground truth. This absence comes from the searches above and is not proven.
- I found no quantitative study comparing VLM free-space pointing accuracy against metric fit success (point lands in free space vs. the object actually fits there).
- 2024–2026 work on *shelf* placement and restocking (retail) was not searched specifically.
