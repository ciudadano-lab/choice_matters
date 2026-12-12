STAGE 7A — Settlements independent of factions (data model only)

Goal
A settlement stops being owned by a faction. faction_id on a settlement becomes an optional affiliation (it may be null or can change later). Factions stay as groups with their own NPCs, relations and population, but they no longer have to own a settlement. This stage is only about the data model and the code that reads it. It adds no new behaviour: no territory, no disputes, no combat. Those come in 7B and 7C.

Part A — Settlement data

In world_content.py, make SettlementSeed.faction_id optional (str | None). Validation: if set, it must reference a known faction. If null, that's valid.
Settlement seeds in content/settlements.json keep their current affiliations, so the starting world is unchanged.
Settlements created in play (via the establish_settlement action and world_state.py defaults) currently default to faction_survivors. Change the default to null. A player-founded settlement has no faction unless one is explicitly set. The action's loyalty effect that targets faction_survivors and faction_leader must keep working. Check what it does for a null affiliation and make it skip cleanly instead of failing.
world_state.py: remove the "faction_id must exist" requirement at line ~69, so a settlement with a null or missing faction_id loads. Keep migration so old saved worlds load unchanged.

Part B — Leaders

Retire leader_npc_id on settlements and factions as the source of truth. Settlement leadership comes from the 6E named characters (character_system.py, characters_content.py), so those become the leaders.
Where the old fields are still read (settlement_tick.py ~1686–1709 leader replacement, world_content.py validation of leader ids, information_layer.py), switch to the 6E leader lookup. If a settlement has no named leader yet, behave the way the code does today when leader_npc_id is None.
Keep the leader_npc_id key on saved data readable, so old worlds load, but nothing new should write to it. Mark it deprecated in a comment.
Faction leader_npc_id in factions.json stays for now (factions are not settlements). Only remove it from settlements.

Part C — Faction population and relations

settlement_tick.py (~1724–1763) recomputes faction population from settlements that belong to a faction. Keep that, but skip settlements with no affiliation.
Faction relations, NPC faction_id and the faction-based information layer remain as they are. The only change is that nothing may assume every settlement has a faction. Search every settlement.faction_id and settlement["faction_id"] read (including world_tick.py, simulation_engine.py, information_layer.py, main.py ~632–661) and make each one handle null.

Part D — Frontend/API
No UI redesign. The settlement payload may now have factionId: null. The front end must not break. If it shows a faction name or color for a settlement, fall back to a neutral "Independent" label. Tell me what you changed in index.html, and I'll give you the exact patch if anything needs it.

Key cautions

The golden test and legacy rules must not change. Do not regenerate the golden file. Everything new is gated for rules="current"; legacy must stay byte-identical.
Every existing world and test must still load. Add a migration test: an old save with faction_id and leader_npc_id loads and behaves the same.
Don't invent behaviour. No territory radius, no mobile factions, no disputes, no new faction creation by players. If you find a place that seems to need one, stop and ask.
Don't touch 6x systems (cohorts, memberships, unrest, characters) except to read the leader lookup.
Seed settlements keep their affiliations, so harness and pacing numbers should not move. Confirm with one small seeded run before and after, using the same seeds, and report any difference.
Don't commit generated output. backend/out and backend/reports are now ignored; keep it that way.

Tests to add

A settlement with faction_id=None loads, ticks 30 days and recomputes faction populations without error.
A player-founded settlement has no affiliation by default, and the establish_settlement action completes.
Leader replacement uses the 6E leader, and an old save with leader_npc_id still loads.
The legacy golden test passes unchanged.

Report back with

The list of changed files and every place a null-safe read was added.
The before/after seeded comparison.
The focused test results and the full backend suite count.
Anything that looked like it needed behaviour change, left undone


STAGE 7B
Goal
Settlements get a territory that grows with their strength. Founding a new settlement inside another group's territory needs permission. When territories overlap, the overlap is shared and contested. Control of an overlap goes to whoever builds up military strength and fortification there. This stage builds the data model and the deterministic rules. It does not add war, combat or disputes (that is 7C). The only things it prepares for 7C are military strength as a number, fortification as an input, and a contested state with a tension value.

Design rules (settled with the user; do not change them)

Settlements are independent of factions (7A is done).
Overlapping territory is shared. There is no owner by default, and age gives no advantage.
A claimant gains exclusive control of the overlapped area only when its control score beats every rival's by a margin and holds that lead for a number of days. Otherwise it stays shared.
A settlement's home area (its own location and a very small radius) cannot be taken by control score. It changes hands only by conquest, which arrives in 7C. Until then it is simply protected.
Founding inside someone's territory needs permission from that settlement. Founding outside every territory needs none.
Factions become mobile (see Part E).

Before coding, check and report

What coordinate system and distance unit the map uses. Do not assume kilometres. Radii must be in the map's own units.
Where a settlement could get a military strength from. Military strength exists only on factions today. Derive a settlement value from its cohorts (guard/soldier-type roles and specializations from 6B/6C.1), the fortified flag, and weapons or ammunition stock if the economy tracks it. Report your proposed formula and where each input comes from before building on it.
How the existing fortify and defend actions record their effect, since fortification must feed the control score.

Part A — Territory radii (all in a new content file, e.g. content/territory.json)

Each settlement has a home radius (tiny, fixed per tier) and an influence radius that grows with military strength and tier. Every number is data-driven with a cap, using a formula like base + strength * per_strength, clamped.
Recompute influence radius on the weekly settlement tick, not every day. Radii change gradually: limit growth and shrink to a maximum per week.
Store radii on the settlement and project them to the client for known settlements only, following the existing information-layer rules (fog of war).

Part B — Founding permission

When a founding action targets a spot inside another settlement's influence radius, the founder must hold permission from that settlement. Founding outside all territory proceeds as today.
Permission is requested through the existing action flow and resolved by a deterministic hash roll, like the 6C join check. Inputs are data-driven: the settlement's outsider_openness (6C), the founder's standing or relation with it, items offered, and a per-settlement minimum requirement that can reflect its leader's traits (6E) or cohort makeup. Do not add random rolls outside the hash-roll system.
Granted permission is recorded (who, when, which settlement) and expires if unused after a data-driven number of days. A refusal blocks founding at that spot, and the player gets a clear reason string.
If a spot lies in several overlapping influences, permission is needed from each.
rules="current" only. Legacy founding stays unchanged.

Part C — Contested overlap

Compute overlapping regions between influence radii. Overlaps are recomputed on the weekly tick and stored as contested regions with the list of claimants and a tension value (0–100).
Tension rises weekly while an overlap persists unresolved, at a data-driven rate, and falls when the overlap ends or is resolved. Do not trigger any consequences from tension yet. Just store and project it.
Add a control score per claimant in each contested region: strength-based, with a fortification multiplier, reduced by distance from the claimant's home. All constants are in content.
A claimant gains control only when its score exceeds every rival by the margin and has kept the lead for N consecutive weekly ticks. It loses control when the lead drops below the margin for N ticks. Report the starting values you choose.
Home areas are excluded from control entirely.

Part D — What control does (keep it small)

Control is just a recorded state and an effect on information and display, for example the region is shown as controlled by X. No resource transfer, taxes, or blocking of players in this stage. Anything that needs rules beyond recording it, stop and ask.

Part E — Mobile factions

A faction currently gets its territory from location types (territory_types). Change that so a faction can have a position and an influence radius from its own military strength, with no settlement required.
Give faction movement a minimal rule: a faction's position changes only through explicit content or later actions, with no autonomous wandering yet. In this stage, store position and radius, and compute overlaps with settlements and other factions the same way as in Part C.
Existing seeded factions keep their present territory. Report how you map that onto the new model without moving any numbers.

Key cautions

The golden test and legacy rules must not change. Do not regenerate the golden file. All new behaviour is rules="current".
Same-seed harness comparison: run the same small seeded harness before and after (the 3-game, 30-day, K=2 careful and best_response run used for 7A) and report whether any row differs. Founding permission and overlaps should not move pacing numbers.
Determinism: all rolls use the existing hash-roll helper with stable keys, and nothing may depend on dict ordering or wall-clock time.
No war, combat or dispute resolution. No new actions beyond the founding permission request. If something seems to need one, stop and ask.
Don't touch the 6x systems except to read membership, outsider_openness and leader traits.
Do not commit generated output. Do not add brief files to the repo root. Keep them in docs/.
Frontend: list every payload field you add (radii, contested regions, tension, control). Do not redesign the UI. Say what index.html needs, and I'll give you the exact patch.

Tests to add

Radii: growth and shrink are limited per week, caps hold, and home radius never changes with strength.
Founding: inside territory without permission is refused with a reason, with permission it succeeds, and outside all territory it needs none. Permission expires, and multi-overlap needs every settlement's permission.
Overlap: two settlements whose radii overlap produce a contested region with rising tension. Control flips only after the margin is held for N ticks, flips back when it is lost, and home areas never flip.
Determinism: same seed gives the same regions, tensions and permission outcomes across two runs.
Legacy and golden unchanged.

Report back with

Answers to the three "check and report" items.
The starting content values and why you chose them.
The changed files and the payload fields added.
The before/after seeded comparison, the focused test results and the full backend suite count.
Anything that looked like it needed behaviour you left ou