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