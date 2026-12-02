# Industrial and Applied Systems for Vision/3D Free-Space and "Does It Fit" Estimation (state as of Nov 2026)

Context: course project = pointing VLM + SAM + LiDAR to count how many more boxes fit on a pallet/shelf. Goal of these notes: which parts are already solved in industry, under which assumptions. Labels used below: **[VENDOR]** = company marketing / press release / vendor-sponsored case study (not independently verified); **[PEER-REVIEWED]** / **[ARXIV]** = academic; **[PATENT]** = patent text (describes claimed methods, not proof of deployment); **[TRADE PRESS]** = journalist coverage, usually relaying vendor claims.

## 1. Robotic palletizing, mixed-case palletizing, truck/container loading and unloading

### Takeaway
Box loading/unloading and mixed-case palletizing are commercially deployed (Boston Dynamics Stretch, Mujin TruckBot, Pickle, Dexterity Mech at FedEx, Jacobi/Photoneo/FANUC cells, Amazon Stow), all using RGB-D/structured-light 3D cameras at close range plus a heightmap/voxel scene model; free space is reasoned about in a robot-fixed metric frame, and box dimensions are either supplied by master data/WMS or measured per item by a 3D camera on the infeed conveyor before placement. Vendors publish almost no quantitative perception results; the most detailed public technical account is Amazon's Stow paper (arXiv 2025), and the academic counterpart is the online 3D bin packing (heightmap + DRL) literature.

### Cited Findings
**Dexterity (DexR -> Mech) + FedEx truck loading**
- 2023: Dexterity and FedEx announced collaboration; DexR mobile robot drives to the back of a trailer and uses two arms to load boxes from a powered conveyor [TRADE PRESS] — [Robotics 24/7](https://robotics247.com/article/dexterity_ai_fedex_collaborate_developing_truck_loading_robot); [The Robot Report](https://www.therobotreport.com/dexterity-partners-with-fedex-to-debut-trailer-loading-robots/)
- Force control is used to "nudge boxes into tightly packed walls" (touch, not only vision, closes the last-cm fit problem) [VENDOR/TRADE PRESS] — [The Robot Report RBR50 2024](https://www.therobotreport.com/rbr50-company-2024/dexterity-stacks-robotics-and-ai-for-truck-loading/)
- July 30, 2026: Dexterity blog announces expansion of Mech trailer loading to FedEx Hagerstown hub, "production at a significantly larger operational scale"; perception via "Foresight world model" using "vision, depth, and touch" that reasons in 3D + time to decide where packages go, balancing space, stability, speed. No packing-density, throughput, robot count, sensor hardware, or statement on whether box dimensions are known a priori [VENDOR] — [Dexterity blog](https://dexterity.ai/blog/fedex-hagerstown-physical-ai-deployment)
- Mech demonstrated at FedEx 2026 Investor Day loading a trailer from a stream of randomly shaped packages; FedEx says it intends to scale trailer loading/unloading across several US hubs [VENDOR] — [Dexterity FedEx case study](https://dexterity.ai/blog/case-studies/fedex)
- No peer-reviewed Dexterity paper found.

**Boston Dynamics Stretch (unloading + some palletizing)**
- Perception mast decoupled from arm; uses "Pick" vision system acquired with Kinema Systems (2019): high-res 2D + 3D vision + ML; pre-trained model detects most packages out of the box; onboard lighting [VENDOR/TRADE PRESS] — [The Robot Report](https://www.therobotreport.com/boston-dynamics-stretch-robot-truck-unloading-palletizing/); [Stretch brochure 2025](https://bostondynamics.com/wp-content/uploads/2024/01/Stretch-Brochure-2025-compressed.pdf)
- Throughput 600–800 cases/h (vendor); semi-autonomous: a human opens the door, verifies contents, and joysticks Stretch into the trailer [VENDOR/TRADE PRESS] — [Stretch brochure 2025](https://bostondynamics.com/wp-content/uploads/2024/01/Stretch-Brochure-2025-compressed.pdf); [The Robot Report](https://www.therobotreport.com/boston-dynamics-stretch-robot-truck-unloading-palletizing/)
- Whitepaper on trailer-unloading problem framing [VENDOR] — [BD whitepaper PDF](https://bostondynamics.com/wp-content/uploads/2023/03/boston-dynamics-tackle-trailer-unloading-woes-whitepaper.pdf)

**Pickle Robot (unloading)**
- Uses two Intel RealSense L515 (LiDAR-based RGB-D) cameras on a KUKA arm for box detection; ~1,600 boxes/h average, ~1,800 peak (as reported) [TRADE PRESS] — [IEEE Spectrum](https://spectrum.ieee.org/no-human-can-match-this-highspeed-boxunloading-robot-named-after-a-pickle)
- Fine-tunes pre-trained generative-AI models plus several smaller ML models for grasp selection, path planning, error detection [TRADE PRESS] — [MIT News, Dec 2025](https://news.mit.edu/2025/robots-spare-warehouse-workers-heavy-lifting-1205)
- Note: L515 has been discontinued by Intel (background knowledge, not verified from sources above); current Pickle sensor stack unknown.

**Mujin (TruckBot unloading, mixed-case palletizing)**
- TruckBot: autonomous truck/container unloader, up to 1,000 loose cases/h, "advanced 3D vision" + MujinController; multi-pick added (MODEX 2024) [VENDOR/TRADE PRESS] — [MMH](https://www.mmh.com/article/mujin_displays_autonomous_unloader/Mujin)
- Mixed-case palletizing with buffering/resequencing launched MODEX 2022; pack formation tied to proprietary 3D vision + motion planning [VENDOR] — [Robotics 24/7](https://www.robotics247.com/article/mujin_unveils_mixed_case_palletizing_other_warehouse_robotics_applications_modex/MHS); [MMH "Solving the mixed case pallet puzzle"](https://www.mmh.com/article/solving_the_mixed_case_pallet_puzzle)
- Patent family "Perception-based robotic manipulation system and method for automated truck unloader" builds a 3D point cloud, converts to voxel model, dimensions candidate boxes; states box configuration/size "cannot be easily predicted in advance". Assignee not shown in search results (likely Honeywell Intelligrated, unverified; NOT confirmed as Mujin or Pickle) [PATENT] — [US 9,938,092](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9938092); [US 11,465,864](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11465864)

**Mixed-case palletizing cells (Jacobi / Photoneo / FANUC, Dematic)**
- Jacobi Robotics + Delta Technology + FANUC: 3D vision measures exact dimensions and orientation of each incoming box in real time; data sent to palletizing software that computes placement [VENDOR] — [Photoneo/Jacobi/Delta](https://www.photoneo.com/mixed-case-palletizing-jacobi-robotics-delta-technology/); [Photoneo/Jacobi partnership](https://www.photoneo.com/jacobi-robotics-partnership-mixed-case-palletizing/)
- Rebl Industries: Photoneo MotionCam-3D captures dimensions + position of random, unknown-size parcels on a moving conveyor [VENDOR] — [Photoneo Rebl case](https://www.photoneo.com/intelligent-palletizing-rebl-industries/)
- Traditional mixed-case palletizers (e.g., Dematic AMCAP, >1,000 cases/h) plan from case master data: stacking rules consider case size, shape, crushability, stability; plan generation and sequencing are decoupled [VENDOR/PATENT] — [Dematic](https://dematic.com/en-us/insights/articles/benefits-of-automated-mixed-case-palletizing); [US 11,305,430 pallet building with flexible sequencing](https://patents.justia.com/patent/11305430)
- No public source found on how Covariant (RFM-1), ABB or FANUC native palletizing products consume WMS box dimensions.

**Amazon Stow (packing items into fabric pod bins) — closest deployed analogue to "how much more fits in this partly-filled shelf bin"**
- Amazon Robotics paper: >500,000 stows in a production fulfillment center; human-level packing density and speed [ARXIV, authored by deployer] — [arXiv 2505.04572](https://arxiv.org/abs/2505.04572)
- Perception: stereo camera array scans pods; an orthographic map feeds space-estimation algorithms that predict space that *could be created* after items in the bin are pushed/reconfigured; estimates refreshed after each stow using kinesthetic info + new images; handles semi-transparent elastic retention bands [ARXIV] — [arXiv HTML](https://arxiv.org/html/2505.04572v1)
- Reported ~85% stow success [TRADE PRESS] — [The Register](https://www.theregister.com/2025/05/13/amazon_robots_make_progress_picking/); also [IEEE Spectrum](https://spectrum.ieee.org/amazon-warehouse-robots-2659064182)
- Related patent "Visual perception and techniques for placing inventory into pods with a robotic workcell" [PATENT] — [USPTO 12,487,587](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12487587)

**Academic online 3D bin packing / palletizing (heightmap-based)**
- Common recipe: container state = top-down heightmap from depth camera, discrete placement actions, stability check/mask, DRL policy, real-robot demo — e.g., GOPT (Transformer DRL, RA-L 2024) builds heightmap from point-cloud segmentation + rectangle detection on a physical testbed [ARXIV/PEER-REVIEWED] — [arXiv 2409.05344](https://arxiv.org/pdf/2409.05344)
- Zhao et al., practically-feasible online 3D-BPP with stability analysis and RGB-D + conveyor robot setup (Sci. China Inf. Sci.) — [arXiv 2108.13680](https://arxiv.org/pdf/2108.13680)
- PUN: pack-and-unpack with heightmap state, real-world demo (CoRL 2022, PMLR v205) — [PMLR](https://proceedings.mlr.press/v205/song23a/song23a.pdf)
- PackMan generalized DRL online packing with arm on conveyor — [arXiv 2007.00463](https://arxiv.org/pdf/2007.00463); rearrangement + stable placement heightmap — [arXiv 2408.09694](https://arxiv.org/abs/2408.09694)

### Inferences
- In palletizing/truck loading, the "how many more boxes fit" question is never answered by perception alone: the incoming box's metric dimensions are known (WMS master data or a dimensioning scan just upstream), the container geometry is known (pallet footprint, max stack height, trailer interior), and the planner queries a metric heightmap. The project's VLM+SAM pipeline essentially tries to recover what these systems get for free (container bounds and item size).
- Industry places one box at a time (online placement) rather than computing a "remaining capacity count"; capacity counting is closer to the load-monitoring products in Section 2.
- Close-range, robot-mounted active depth (structured light/ToF, L515, Photoneo) is the norm; long-range LiDAR is not typical for placement.
- Touch/force feedback (Dexterity, Amazon Stow kinesthetics) is used to compensate for perception error in tight fits — a signal that pure vision fit estimation is not considered reliable enough at cm tolerances.

### Gaps
- No quantitative, independent accuracy numbers for any vendor's free-space estimation or packing density (Dexterity, Stretch, Mujin, Pickle all vendor-reported).
- Could not confirm whether Dexterity Mech receives box dimensions from FedEx systems or measures them in-line.
- No public technical details found for Covariant RFM-1 palletizing, ABB or FANUC native vision palletizing products.
- Assignee of the "perception-based truck unloader" patent family not verified.

## 2. Trailer/container load monitoring, fill-rate measurement, and pallet dimensioning/cubing

### Takeaway
Trailer fill measurement is a mature commercial product (Zebra SmartPack Trailer, TM2000 depth+RGB sensor mounted at the dock door) whose patented core is simple geometry on a fixed-viewpoint depth image: find the current package wall depth (histogram peaks) relative to known trailer length and compute fullness/wall density. Pallet/parcel dimensioning is a solved, certified (legal-for-trade, NTEP) problem under strict assumptions: fixed overhead sensors, controlled scan zone, cuboid or known shapes.

### Cited Findings
- Zebra SmartPack Trailer / TM2000: depth sensor + RGB camera at the dock door; captures point cloud to build a 3D image of the trailer interior during loading; depth range 54 ft (16.5 m); server software computes load metrics (fullness, density, load rate, near-complete) [VENDOR] — [TM2000 spec sheet](https://www.zebra.com/us/en/products/spec-sheets/smartpack/tm2000.html); [spec PDF](https://www.zebra.com/content/dam/zebra_dam/en/spec-sheets/tm2000-spec-sheet-en-us.pdf); [MHL News](https://www.mhlnews.com/new-products/real-time-visibility-loading-operations-new-products)
- Claimed outcomes: launch (2017) claim of raising trailer utilization from ~70% to 85%+; later "independent analysis" cited by Zebra of 2–4% load volume efficiency gain (independent analysis not itself found) [VENDOR] — [Zebra 2017 press release](https://investors.zebra.com/news-and-events/news/news-details/2017/Zebra-Unveils-SmartPack-Solution-to-Bring-Visibility-thats-Visionary-into-Loading-Operations/default.aspx); [Post & Parcel](https://postandparcel.info/?p=79724); [Zebra blog 2020](https://www.zebra.com/gb/en/blog/posts/2020/how-to-ship-more-goods-using-fewer-trucks-and-containers.html)
- Patent US 10,657,666 "Systems and methods for determining commercial trailer fullness": 3D depth camera, segment wall vs non-wall points, histogram of depths with peak finding to locate the farthest package wall, average wall vs total trailer depth [PATENT] — [Google Patents](https://patents.google.com/patent/US10657666)
- Patent US 10,628,772 "Computing package wall density": argues door-to-farthest-wall distance is incomplete; scores density of each wall as built (i.e., detects gaps/voids within a wall) [PATENT] — [Google Patents](https://patents.google.com/patent/US10628772)
- Patent US 11,763,439 "Assessing trailer utilization": normalized region height based on trailer length divided by average box depth — i.e., explicitly uses an average-box-size assumption to convert geometry into box-count-like utilization [PATENT] — [Google Patents](https://patents.google.com/patent/US11763439)
- Container fill estimation patent family (Mexican counterpart "Métodos y sistemas para estimación de llenado de recipientes") [PATENT] — [MX389489B](https://patents.google.com/patent/MX389489B/es)
- Dimensioners: CubiScan 75 uses an overhead 3D camera, NTEP capacities listed for cuboidal/known shapes only; CubiScan 150 holds NTEP, Measurement Canada, NMI legal-for-trade approvals; Cubiscan S9 pallet tower uses a laser while the pallet rotates [VENDOR/TRADE PRESS] — [MMH "Weighing in with dimensioning systems"](https://www.mmh.com/article/weighing_in_with_dimensioning_systems/CubiScan)
- Rice Lake iDimension PWD/LTL overhead pallet dimensioning systems list NTEP certificate 19-076; Mettler-Toledo TLD870 has NTEP datasheet [VENDOR] — [Rice Lake iDimension PWD](https://ricelake.com/products/idimension-pwd-pallet-weighing-and-dimensioning-system); [Rice Lake iDimension LTL](https://www.ricelake.com/products/idimension-ltl-ltl-xl-pallet-dimensioning-system/?print=true); [Mettler TLD870 NTEP datasheet](https://www.mt.com/dam/Cargoscan/PDF/2020/datasheet/TLD870_Datasheet_NTEP_EN.pdf)
- Legal-for-trade status only holds when the system is used per its approval conditions (scan zone, object types) [TRADE PRESS] — [Supply Chain 24/7](https://www.supplychain247.com/article/weighing_in_with_dimensioning_systems)

### Inferences
- Trailer fill monitoring answers "what fraction of volume is used", not "how many more of box X fit"; converting to a count requires the box-size assumption (cf. US 11,763,439's average box depth). This is exactly the step the project performs with SAM+LiDAR box measurement.
- The enabling assumptions are: fixed calibrated sensor at the door, known container geometry (trailer length/width/height), loading proceeds front-to-back in walls so a single depth measurement summarizes fill.
- Dimensioners show the metrological ceiling: certified accuracy requires a controlled fixture; a handheld/mobile LiDAR+VLM setup should not expect legal-for-trade-like precision.

### Gaps
- Could not find the "independent analysis" behind Zebra's 2–4% figure, nor published accuracy of fullness estimates.
- Did not verify the specific NTEP certificate numbers in the NCWM database or Cubiscan pallet (S9) certification status.
- Did not investigate competing dock-door products (e.g., other 3D load monitoring vendors) due to tool budget.

## 3. Retail shelf monitoring: out-of-stock / shelf-gap detection

### Takeaway
Retail OOS detection is widely deployed (Simbe Tally robots, Focal Systems fixed cameras, formerly Bossa Nova at Walmart) but is framed as per-SKU presence/facing compliance against a planogram, not metric "how many units fit"; the planogram already encodes facing counts and capacity, so a missing-facings count substitutes for metric gap measurement. Academic work is mostly 2D detection of empty regions with small datasets; SKU-110K is a dense product-detection dataset, not a gap dataset.

### Cited Findings
- Simbe Tally: autonomous robot scans aisles 2–3x/day, flags out-on-shelf items and *missing facings*; reported average 740 OOS events/store/day; "shelf-to-stock comparison" with backroom data to find "plugs" (other product filling a gap) [VENDOR] — [Simbe homepage](https://www.simberobotics.com/); [Simbe Vision](https://www.simberobotics.com/store-intelligence/simbe-vision); [Simbe insights](https://www.simberobotics.com/resources/insights/how-merchants-can-deliver-excellence-and-maximize-on-shelf-availability)
- Focal Systems: fixed shelf cameras, hourly scans; claims 200M products/day at >95% accuracy and ~1M OOS events/day; "AdaPOG" re-allocates facings for SKUs that repeatedly sell out [VENDOR] — [Focal AdaPOG](https://focal.systems/adapog)
- Bossa Nova (Walmart program, dropped 2020): RGB + point cloud; 2020 model camera reads full shelf depth front-to-back; for produce it identifies gaps in displays rather than counting [TRADE PRESS] — [The Robot Report 2020](https://www.therobotreport.com/bossa-nova-2020-inventory-robot-includes-sharper-vision-for-brick-and-mortar-retailers/); [VentureBeat](https://venturebeat.com/ai/bossa-nova-unveils-inventory-robot-for-small-stores); [Walmart drops Bossa Nova](https://www.therobotreport.com/walmart-drops-bossa-nova-inventory-program-highlighting-retail-robotics-challenges/)
- Depth-based shelf gap detection known failure: transparent/translucent products produce false gaps; patent corrects depth maps for this [PATENT] — [CIPO 3095182](https://brevets-patents.ic.gc.ca/opic-cipo/cpd/eng/patent/3095182/summary.html)
- Zebra (Symbol) patent on gap detection in support structures with peg regions (shelf/peg-hook gap detection) [PATENT] — [US 11,080,566](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11080566)
- Šikić et al., Sensors 2024: two-stage deep OOS detector; states only one public OOS image dataset existed and it was point-annotated (no width/height), so they built their own (classes: fully empty, frontal OOS) with synthetic pretraining [PEER-REVIEWED] — [PMC10819825](https://pmc.ncbi.nlm.nih.gov/articles/PMC10819825)
- Real-time empty-shelf detection ML pipeline (Yilmazer & Birant-style YOLO on WebMarket images, pseudo-labelling) [ARXIV] — [arXiv 2205.13060](https://arxiv.org/pdf/2205.13060)
- SKU-110K: 11,762 images of densely packed retail shelves for product detection — no gap labels [secondary description] — [PMC10819825](https://pmc.ncbi.nlm.nih.gov/articles/PMC10819825)
- Community empty-shelf datasets exist on Roboflow (CC BY 4.0, unvetted provenance) — [Roboflow Universe](https://universe.roboflow.com/sarib/empty-spaces-detection-in-shelf-data-svnk2)
- Planograms define facings per product and shelf unit capacity; image tools compare shelf photos against planogram to flag "fewer facings than planned" [VENDOR/blog] — [iTWire](https://itwire.com/guest-articles/guest-opinion/on-shelf-availability-how-planograms-help-retailers-reduce-stockouts); [SymphonyAI](https://www.symphonyai.com/retail-cpg/shelf-availability)

### Inferences
- Retail sidesteps metric fit estimation via the planogram prior: the expected product, its facing width and count are known per shelf location, so "how many fit" = planned facings − detected facings. Metric gap size is used, if at all, implicitly via depth (Bossa Nova point clouds, depth-correction patents).
- An open academic niche: no public benchmark found that annotates gap *metric size* or "number of units that would fit" — the project's counting task appears not to have a standard dataset.

### Gaps
- No vendor publishes how gap facings are counted or whether gap width in cm is computed; no independent accuracy audits found.
- Trax specifics not researched (tool budget).
- Did not find a peer-reviewed paper that converts gap width into a unit count using product dimensions.

## 4. Warehouse rack slot occupancy / free-location detection (drones, fixed cameras)

### Takeaway
Empty-location detection in pallet racking is a deployed commercial feature (Gather AI, Verity, Corvus, Stereolabs fixed depth cameras), relying on a structured rack grid, known location IDs from the WMS, and barcode/label reads; Gather AI additionally reports per-location "occupancy percentage" and inferred case counts, which is the closest commercial analogue to "how many more fit", but its method and accuracy are unpublished. Academic work is thin (RackLay).

### Cited Findings
- Gather AI (Apr 2024): drones photograph each location (up to 900 pallets/h); CV reads barcodes/text, detects empty locations, compares with WMS; "Location Occupancy" measures "the space available on a pallet" and shows occupancy percentages to find consolidation opportunities (honeycombing); "Inferred Case Count" estimates cases on full/partial pallets vs WMS. No accuracy figures; efficiency claims only (90% less manual counting time; "87% more efficient") [VENDOR] — [Robotics Tomorrow press release](https://www.roboticstomorrow.com/news/2024/04/16/gather-ai-offers-warehouses-the-first-drone-powered-inferred-case-count-and-location-occupancy-capabilities/22404); [Robotics 24/7](https://www.robotics247.com/article/gather_ai_to_offer_inferred_case_count_location_occupancy/data_management); [Gather AI product page](https://www.gather.ai/ai-powered-drones)
- Verity: drones run daily cycle counts and empty-bin checks across >10,000 pallet locations at Haleon; inventory accuracy reported 99.8% (vendor case study); also RFID-based item localization at Maersk (2025) [VENDOR] — [Robotics 24/7 Haleon case study](https://www.robotics247.com/article/case_study_haleon_strengthens_supply_chain_performance_with_verity_drones); [AJOT Maersk](https://www.ajot.com/news/maersk-north-america-taps-technology-solution-from-verity-for-warehouse-inventory-management)
- Corvus Robotics: autonomous self-launching/landing drones without location markers; no public empty-location method found [TRADE PRESS, ~2020] — [MMH "Eyeing vision for inventory improvements"](https://www.mmh.com/article/eyeing_vision_for_inventory_improvements/Corvus_Robotics)
- Stereolabs VisionLog: fixed depth cameras report each pallet slot as empty/full and pallet type, feeding AMR planning [VENDOR] — [Stereolabs](https://stereolabs.com/visionlog/pallet-occupancy-monitoring)
- Roboflow tutorial (Jan 2026): VLM/detector finds rack slots and pallets; slot occupied iff a pallet bbox center falls inside the slot — rack_slot must be detected even when empty [blog] — [Roboflow blog](https://blog.roboflow.com/capacity-planning-for-warehouse-racks/)
- RackLay (ICVGIP 2021): monocular RGB -> top-view and front-view layouts of rack shelves and objects; frames shelf occupancy estimation as core task [ARXIV/PEER-REVIEWED] — [arXiv 2103.09174](https://arxiv.org/pdf/2103.09174v3)
- Survey of CV in logistics/warehousing incl. occupancy/completeness checks [ARXIV] — [arXiv 2304.06009](https://arxiv.org/pdf/2304.06009)
- Patent: ML inventory tracking outputs number of vacant spaces per rack bay [PATENT] — [USPTO 12,361,374](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12361374)

### Inferences
- Binary empty/occupied per slot is solved commercially because racks impose a fixed grid of slot IDs and the WMS says what should be there. Partial-occupancy/"how many more cases fit" is marketed (Gather AI) but with no published method or accuracy — this is the closest commercial overlap with the project and its exact accuracy is an open question.
- The Roboflow "detect slot even if empty" design mirrors the project's need to localize the container (pallet/shelf) independently of its contents.

### Gaps
- No independent or peer-reviewed accuracy for empty-location or occupancy-percentage detection from any drone vendor.
- Unknown whether Gather AI's occupancy uses depth/LiDAR or monocular RGB + known pallet/case dims.
- Corvus current product details (and Dexory, Vimaan) not researched in depth.

## 5. Automated parking: slot detection and free-space detection (brief)

### Takeaway
Parking-slot detection is a mature benchmarked problem: camera-based detection on surround-view fisheye (PS2.0 dataset, near-saturated scores) relies on painted markings; production ultrasonic systems find free gaps between parked cars via range-based occupancy grids; LiDAR approaches add occupancy from 3D. The defining assumption is a known target size (a car) and a known ground plane.

### Cited Findings
- PS2.0 (Tongji Parking-slot Dataset 2.0) + DeepPS (IEEE TIP 2018): surround-view images from four fisheye cameras; 9,827 train / 2,338 test images, 6 condition categories; DCNN detects marking points then classifies point pairs into slots [PEER-REVIEWED] — [DeepPS project page](https://cslinzhang.github.io/deepps); [paper PDF](https://cslinzhang.github.io/deepps/parkingslot.pdf)
- PS2.0 images 600x600 px covering 10 m x 10 m; no occupancy labels (later works label manually) [ARXIV] — [arXiv 2108.06185](https://arxiv.org/pdf/2108.06185)
- Reported precision/recall: DeepPS ~95.7/87.6 (as reported in later comparison); attentional GNN 97.05/90.70; later methods ~99.7/99.4; benchmark considered near-saturated partly because train/test images are similar [ARXIV] — [arXiv 2104.02576](https://arxiv.org/pdf/2104.02576); [arXiv 2003.02445](https://arxiv.org/pdf/2003.02445); review [Sensors 2023 PMC10422310](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10422310/)
- LiDAR slot detection + occupancy from 3D (MDPI Vehicles 2024); notes ultrasonic sensors cannot see markings and fail on wide open spaces [PEER-REVIEWED] — [MDPI Vehicles 6(4):83](https://mdpi.com/2624-8921/6/4/83)
- Ultrasonic parking-space identification from grid-cell occupancy [PATENT] — [USPTO 12,248,107](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12248107); LiDAR free-space generator: 3D point cloud in ROI -> 2D occupied-grid feature map [PATENT] — [USPTO 12,517,257](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12517257)
- Low-cost odometry-free LiDAR perpendicular parking (ITSC 2019) [PEER-REVIEWED] — [PoliMi PDF](https://re.public.polimi.it/retrieve/e0c31c10-66ef-4599-e053-1705fe0aef77/autonomous_parking_accepted_distr.pdf)

### Inferences
- Parking "does it fit" = compare free-gap length/width (from ultrasonic/LiDAR occupancy grid) to known vehicle footprint + margin; structurally identical to "does a box of known size fit in this gap", but 2D (ground plane) and with a single known object size.

### Gaps
- Did not collect commercial ultrasonic park-assist accuracy specs (Bosch/Valeo) or AV free-space benchmarks (e.g., occupancy prediction challenges) due to budget.

## 6. What assumptions make these solvable, and what remains open

### Takeaway
Every deployed system leans on at least two of: (a) known item dimensions (WMS master data, in-line dimensioner, planogram, or a car footprint), (b) known container geometry/grid (pallet footprint and stack limit, trailer interior, rack slot IDs, painted parking lines), (c) fixed or robot-calibrated metric viewpoint with active depth, and (d) a closed-loop correction (force/touch, re-scan after each placement, human exception handling). Open problems: counting remaining capacity from a single uncalibrated/mobile view without known item or container dimensions, under occlusion and with irregular/deformable items, and published accuracy for any of it.

### Cited Findings
- Known item dims: palletizing plans from case size/crushability master data [PATENT/VENDOR] — [US 11,305,430](https://patents.justia.com/patent/11305430); or measured per-box by 3D camera upstream [VENDOR] — [Photoneo/Jacobi](https://www.photoneo.com/mixed-case-palletizing-jacobi-robotics-delta-technology/)
- Known container + fixed viewpoint: dock-door depth sensor with known trailer depth [PATENT] — [US 10,657,666](https://patents.google.com/patent/US10657666); average box depth used to normalize utilization [PATENT] — [US 11,763,439](https://patents.google.com/patent/US11763439)
- Planogram prior replaces metric reasoning in retail [VENDOR] — [Focal AdaPOG](https://focal.systems/adapog); [Simbe](https://www.simberobotics.com/)
- WMS prior for rack slots [VENDOR] — [Gather AI press release](https://www.roboticstomorrow.com/news/2024/04/16/gather-ai-offers-warehouses-the-first-drone-powered-inferred-case-count-and-location-occupancy-capabilities/22404)
- Closed loop + "creatable" space estimation (push items aside) still only ~85% stow success at scale [ARXIV/TRADE PRESS] — [arXiv 2505.04572](https://arxiv.org/abs/2505.04572); [The Register](https://www.theregister.com/2025/05/13/amazon_robots_make_progress_picking/)
- Humans still in loop for Stretch positioning/door opening [TRADE PRESS] — [The Robot Report](https://www.therobotreport.com/boston-dynamics-stretch-robot-truck-unloading-palletizing/)
- Depth failure modes (transparent products -> false gaps) [PATENT] — [CIPO 3095182](https://brevets-patents.ic.gc.ca/opic-cipo/cpd/eng/patent/3095182/summary.html)
- Lack of public gap datasets with size annotation [PEER-REVIEWED] — [Šikić et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10819825)

### Inferences
- Solved (under assumptions): placing a known/measured box into a robot-observed heightmap (palletizing, truck loading); volumetric fill % of a trailer from a fixed sensor; legal-for-trade cuboid dimensioning in a fixture; binary slot empty/occupied in racks; per-SKU OOS against a planogram; marked parking-slot detection.
- Not solved / not publicly demonstrated: (1) open-vocabulary identification of the container and the "unit" item from language/pointing (VLM role in the project) without a WMS/planogram; (2) remaining-capacity *count* from a single mobile view with partial occlusion of the far region; (3) uncertainty-aware counts (vendors give no error bars); (4) benchmark data with ground-truth "number of additional items that fit". These are the defensible novelty points for the project.
- The project's pipeline maps naturally onto industry components: VLM pointing ~ replaces WMS/planogram semantic prior; SAM + LiDAR box measurement ~ replaces in-line dimensioner; free-space count ~ trailer-fullness / heightmap placement logic. Comparing against an "oracle known-dims" baseline mirrors the industrial assumption.

### Gaps
- No public head-to-head accuracy comparison of any commercial free-space/occupancy product exists in sources found; all performance numbers above are vendor-reported unless marked otherwise.
- Industry analyst reports (e.g., Interact Analysis, Gartner) on deployment counts were not consulted.
