STAGE 6E — Named NPCs on demand, with a cap per settlement, plus compact prompt summaries
Current rules only. Legacy rules, the golden test and frozen content must not change.

GOAL
Settlements get a small number of named, stable people (a leader, cohort representatives, a foreman) who are created only when something needs them. The engine owns who they are (name, role, traits, status). The LLM only narrates them. They are created once and kept, up to a cap per settlement, so the narration can refer back to the same people over time.

PART A — Data model
A1. Add a top-level `characters` list on WorldState, modelled on `cohorts` and `memberships`: empty on legacy and old rooms, round-tripped by WorldState.from_dict/to_dict. Each record:
    id (stable sha256 of world_seed + settlement_id + role + ordinal), name, settlement_id, cohort_id (nullable), role (an id from content, e.g. leader, representative, foreman, gatekeeper), tags (copied from the cohort when there is one), traits (2-3 open strings from content pools), outsider_openness (0-100, copied from the cohort or the settlement average, nudged by traits), status ("active" | "departed"), created_day, departed_day (nullable).
A2. Do NOT store attitudes toward players, memories or dialogue in this stage. Do not generate biographies or text in the engine. Name, role, tags and traits only. The LLM invents nothing that is stored.

PART B — Content (new content/characters.json, validated by characters_content.py, same style as cohorts_content.py)
B1. roles: each with id, label, the cohort tags it may be drawn from (an empty list means any cohort), whether it needs a cohort at all (the leader does not), at most how many active per settlement, and the trait pools it uses.
B2. name pools: given names and family names, large enough to avoid frequent collisions (at least 80 of each). Names are picked by sha256 hash of the character id, never by random.
B3. trait pools: open strings with a short meaning each, in at least these groups: temperament (calm, hot-headed, cautious), outlook (trusting, suspicious, pragmatic), and skill leaning (resourceful, stubborn, charismatic). A character gets one trait per group the role uses, picked by hash.
B4. caps: max_active_per_settlement by settlement tier (start with 3, 5, 8, 12), and a world-wide max_active_total. Validate that every number is positive and every role referenced exists.
B5. All numbers live here. No names, traits or thresholds in Python.

PART C — Creation on demand
C1. Add character_system.py with a single entry point ensure_character(world, settlement, role, cohort=None, *, day) that returns the existing active character that fits (same settlement, role and, when given, cohort), or creates one if the caps allow, or returns None if the caps do not. It must be deterministic and idempotent: calling it twice for the same need must return the same person.
C2. Call it from exactly these places in this stage:
    - Unrest events: when an event fires, attach the leader (and the representative of the affected cohort, if the event has one) to the event record as characterId/characterName (and cohortCharacterId/cohortCharacterName). Events keep working if no character can be created because of the caps.
    - join_settlement: when a join is accepted or rejected, attach the settlement's gatekeeper (role "gatekeeper", drawn from any cohort) to the result as characterId/characterName.
    - Nothing else. In particular do not create characters during the daily tick for every settlement.
C3. Lifecycle:
    - A representative becomes "departed" (departed_day set) when its cohort count drops to 0 or the cohort no longer exists. A settlement that is abandoned makes all its characters departed. Departed characters stay in the list but do not count toward the caps.
    - A departed role can be filled again by a new on-demand call, with a new ordinal so the id differs.
    - Do not kill, age or change characters in any other way in this stage.
C4. Name uniqueness: a character's name must be unique among all active characters in the world. On a collision, take the next hash-derived candidate (deterministically). Never use random or time.

PART D — Projection and prompt summaries
D1. The full `characters` collection is removed from client state, exactly like `cohorts`. 
D2. For settlements the player knows well (the same known-level rule used for cohort summaries), the client gets a compact summary: at most N characters (from content), each with name, role label and traits, nothing else (no ids, no openness, no tags). 
D3. Narration context gets one line per known settlement in the existing capped style (for example "Leader: Mara Voss (calm, pragmatic); Farmers' rep: Tomas Reed (suspicious)"), capped by a content value (start with 140 characters). Truncate cleanly at a name boundary, not mid-word.
D4. Unknown settlements show nothing. Another player never sees characters of a settlement they do not know.
D5. When an unrest event or a join result carries a character, include only the name and role in the narration line for that event, using the same cap style.

CAUTIONS
- Everything is gated on rules == "current". Legacy output must be byte-identical and the golden test must pass unchanged.
- Determinism: no random module, no time, no iteration over unordered sets or dicts when order affects results. Sort by id. No state that depends on which player acted first (lockstep must still work). Preview and apply must give the same result, and a rejected action must not create a character.
- Old rooms must load: a missing `characters` key becomes an empty list. Do not create characters retroactively.
- Cohort ids, membership data and every other existing record must stay unchanged.
- Performance: ensure_character must not scan the whole world per call. Look up by settlement id with one pass or a small index. Report the 1000-day, 3-seed runtime before and after. Characters are created rarely, so there should be no measurable change.
- Do not touch the frontend. Do not add new player actions in this stage (talking to an NPC is a later stage).
- Do not invent personalities, backstories or dialogue in code or content beyond the traits.

TESTS
1. Content validation: duplicate role ids, an unknown trait group or role reference, non-positive caps, and too-small name pools are rejected.
2. ensure_character is deterministic and idempotent: two calls give the same person, and two separate worlds with the same seed give the same names.
3. The cap per tier is enforced: asking for more roles than the cap returns None and does not create anyone; departed characters free their slot; the world-wide cap is enforced.
4. Names are unique among active characters, including after a forced collision.
5. An unrest event attaches a leader and, where relevant, a representative, and still works when the cap blocks creation.
6. join_settlement attaches a gatekeeper on both acceptance and rejection; a rejected or invalid join creates no character when the action is rejected before the roll (for example unknown settlement).
7. A cohort dropping to 0 departs its representative; an abandoned settlement departs everyone; a new call fills the role with a new id.
8. Projection: the client never receives the characters list; known settlements get the capped summary; unknown settlements get nothing; another player's view of a settlement they do not know has nothing; the narration line respects the cap and breaks at a name boundary.
9. Legacy rules create no characters; golden test unchanged.
10. Old room without the key loads and runs a current-rules day.
11. 1000-day, 3-seed simulation: no change in final populations or statuses from the current commit, cohort counts equal population every day, the number of characters stays within the caps, and report how many were created per seed.

When you finish, report: files changed, content keys added, the counts of names and traits, test counts, the full suite result, the characters created per seed, the runtime before and after, and anything you chose differently from this prompt and why.