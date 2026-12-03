FARMS, ENVIRONMENT AND SETTLEMENT GROWTH (rules="current" paths only; golden/frozen untouched;
engine owns all numbers; all numbers in content/*.json validated by pydantic; deterministic hashing,
sorted-id iteration; no LLM calls inside the tick)

STAGE 0 (audit, report only): does the world have any calendar/season concept (currentDay -> year?),
any environment data on districts/locations, how facilities/deposits extension points from Phase 4.5
are structured, how effect handlers are registered (to add a new effect type), how planFeatures are
extracted/validated, how store caps and subsistence currently work in settlement_tick. Propose how
farms attach to locations, and where seasons should come from (default: a 360-day year, four 90-day
seasons, in content). Wait for my go-ahead.

STAGE A: environment profiles
- content/environment.json: per district role, ranges for terrain, soil_fertility, water_access,
  cold, contamination; per location type modifiers (paved lot = soil x0.2, greenhouse = climate
  independent, farmstead = soil x1.3, riverside = water+).
- Generate deterministically per room seed into world.districts[].environment; normalise old rooms.
- Expose to the player only what they would know (information layer): vague descriptors, not numbers.
- Tests: determinism, ranges, rural vs industry differences, old-room normalisation.

STAGE B: crops and farms (engine)
- content/crops.json: id, requirements (allowed terrains, min fertility, min water, max cold,
  season window), growing_days, labor_per_plot, water_use, yield_per_plot, tool/seed needs, risks
  (frost, drought, pests, raids, zombies). Crops: wheat, maize, potatoes, beans, root vegetables,
  rice (needs flat, wet, warm), orchard (slow, long-lived).
- Farm record in world state: id, location, owner, crop, plots, condition, plantedDay, readyDay,
  status. Daily growth step in the world tick; harvest event deposits food to the settlement store
  (or the owner's resources if none), capped by store caps. Yield = plots x crop yield x fertility
  match x water match x season match x labor factor x tool factor x condition x plan factor x risk
  rolls (deterministic hash of seed, farm, day). Size is limited by labor and tools; diminishing returns.
- Improvements (terracing, irrigation channel, compost, fencing, greenhouse) as data that adjust the
  environment multipliers within caps; they cost labor/materials/time.
- Tests: rice fails in hills, potatoes survive cold, season windows, labor cap, determinism,
  harvest cap, risk rolls, old rooms.

STAGE C: action and plan quality
- New registry action make_farm (live) with a handler: choose crop (validated against the environment;
  if unsuitable, substitute the best viable crop and record a strippedClaim/reason), plots, tools.
  Extend planFeatures with crop, size, irrigation, fencing, labor, tools; the engine validates them
  against inventory and environment and turns them into bounded modifiers (cap documented).
- Parse prompt: add the action and the facts to extract; the feasibility layer decides
  grounded/partial/impossible with reasons. Narrator receives the engine's reasons.
- Tests: end-to-end parse fallbacks, partial path, cap behavior, existing actions unchanged.

STAGE D: settlement integration + migration (replaces the previous migration prompt)
- Starting settlements get 1-2 seeded farms matching their district; small foraging baseline for
  small settlements (diminishing returns); capacity derived from food production vs consumption and
  exposed as settlement.capacity for later layers.
- Weekly arrivals and departures: expected arrivals = growth_rate x population x max(0, 1 - population/
  capacity) x attractiveness; group sizes from a content distribution (2-8, weighted small); departures
  when starving, unstable or over capacity. Rolls = sha256(world seed, settlement id, week index, kind).
  Default growth_rate 0.042/week (about 400 people after two years from ~24; tier 3 in ~13 rounds).
- Tiers: thresholds data-driven (30/100/200); population_cap above the tier 4 threshold; frontend uses
  the server's settlement.tier. Crowding hooks near capacity (small unrest/morale effects). Arrival and
  departure world events with retention limits and discovery rules.
- Tests: determinism, size-proportional growth, departures, capacity, farm effect on capacity.

STAGE E: harness + acceptance
- world_sim: population over 100/300/730 days across 30 seeds: mean, spread, tier shares, rounds to each
  tier, no runaway/negative values, mild-shortage collapse rate before/after, farm yield by district role
  and season, share of failed farm attempts by environment. State the runtime first; narrow runs.
- Short frontend note: what fields the UI needs for a farm marker (I will write the snippet).

After EACH stage: full suite, golden sha256, short report, then STOP.