## 2026-11-24/25 — GPT 6.2 astra on NFPA 13 fire-code clearance vs viewing angle

Same task in all three runs: tight questions (the extra pallet clears the code by exactly 1.5 in, or misses it by
exactly 1.5 in while still fitting physically), bay size given in the prompt, reasoning effort high.
Success rate = correct yes/no answers / questions ("cannot tell" counts as a failure).

| view angle | date | input data | results | correct | success rate |
|---|---|---|---|---|---|
| 0° (square) | 2026-11-24 | `isaac_sim_scenes/firecode_rack_scenes_tight/` (4 scenes, 15 questions) | `results/2026-11-24_224417_openai_gpt-6.2-astra_firecode/` | 15/15 | 100% |
| ~25° (25–27°) | 2026-11-24 | `isaac_sim_scenes/firecode_rack_scenes_tight_oblique/` (4 scenes, 15 questions) | `results/2026-11-24_224538_openai_gpt-6.2-astra_firecode/` | 15/15 | 100% |
| 50–60° | 2026-11-25 | `isaac_sim_scenes/firecode_rack_scenes_tight_oblique55/` (12 scenes, 26 questions) | `results/2026-11-25_062929_openai_gpt-6.2-astra_firecode/` | 14/26 (9 "cannot tell", 3 wrong) | 54% |

**Summary:** astra 6.2 doesn't do so well when it's looking at the rack from a slanted angle. It is perfect looking
squarely and at ~25°, but at 50–60° it drops to 54%, barely above always answering "no" (11/26 = 42%). Also very expensive, getting these simple results costed 15 CAD.
