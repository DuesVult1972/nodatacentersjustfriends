# NO DATA CENTERS, JUST FRIENDS — UI V2 / CLAUDE CODE HANDOFF
Date: November 20, 2026
Status: Product and visual design direction. Implement against actual repo; images are generated concept art, not final production-ready animation assets.

## First: superseding decisions
This handoff REPLACES the prior UI specification where conflicting. In particular:
- **REMOVE the Light/Heavy toggle and manual workflow choice.** One assistant, one chat, automatic model orchestration. Earlier instructions requiring explicit model selection are obsolete.
- **Contribution is required to access shared network inference.** The prior optional-contribution wording is obsolete for network access. Users explicitly consent to compute/downloads; local-only features can remain separate. Contribution must be verified useful work, not just uptime or running a model for yourself.
- **Default UI is bold, colorful, playful, character-driven.** Earlier mild/pastel generic tech styling is superseded. Optional minimalist monochrome theme may remain but is secondary.
- **Live global/regional network MAP** is a core screen, not merely numerical counters. Protect contributor privacy.

## Brand and thesis
Public name: **No Data Centers, Just Friends** (NDCJF). Engine: **Nodatacentersjustfriends**.
Tagline candidate: **Big AI. Small devices. Together.**
Emotional territory: the digital frontier; independent people, grassroots cooperation, friendly competition, exploration, and collective capability without a central data-center owner. Avoid corporate AI imagery, cyberpunk, dystopia, or partisan slogans. Product must feel welcoming and useful, not ideological or childish.

## Art direction — chosen
**Ask Jeeves meets Tamagotchi meets vintage 1930s full-color rubber-hose animation**, filtered through modern accessible mobile UI. Think original hand-inked cel-cartoon personality: strong silhouettes, black outlines, bright orange/cream/forest-green/mustard, tactile print textures, expressive exaggerated poses, big playful headings, tactile buttons, badges, cartographic motifs, and warm cream paper-like backgrounds. No exact copying of existing Disney characters, trade dress, or protected character designs.

### Mascot: THE FOX SCOUT (selected)
- Anthropomorphic **orange fox**: clever, resourceful, independent, mischievous but kind.
- Large expressive ears, cream muzzle and tail tip, oversized white gloves and boots, bright eyes, recognizable grin.
- Scout outfit: **yellow/tan shirt, green neckerchief, scout cap with pine emblem, brown shorts, cross-body satchel**. The character sheet in `assets/fox_scout_character_sheet.png` is the **PRIMARY reference / second design** chosen by user. Keep consistent proportions and costume across every state.
- `assets/fox_scout_alternate.png` is exploratory only; do not substitute its feathered hat / map / costume for the selected second design.
- Character actions: greeting/wave, thinking, sly 'aha', unfolding a map, whistle 'calling the crew', inviting new friends, idle/napping when appropriate, happy celebration after verified result, graceful error/try again.
- Fox is the user-facing singular AI companion. The network is the crew/neighborhood; do not anthropomorphize fake users or imply a real person answered.
- Animation: small hand-drawn loop / squash-and-stretch; honor prefers-reduced-motion; avoid constant distracting motion while typing.
- Name for fox **NOT FINAL**: internally use `FoxScout`; avoid hardcoding 'Buddy' as final brand name.

## One-chat experience — critical behavior
Welcome greeting: **“Hey, friend. What do we want to compute today?”**
No mode picker. No user workflow decision. No forced interview. A small local Qwen model (~7B target, smaller if device constraints demand) maintains fast conversational context, answers suitable questions, and automatically prepares structured batched work for distributed Qwen3-235B-A22B MoE when appropriate. The system decides if/when Heavy is useful, submits jobs asynchronously, and continues the conversation while queued. Users may ask questions and clarify in the same thread while the crew works. The final response appears in the same conversation. Make escalation policy tunable, observable, and correctable; do not claim 235B operational until validated.

### User-facing state language
- Local work: **“Scout's thinking…”**
- Escalation: **“Calling in the crew!”** (fox whistle animation)
- Queued: **“Your friends are on it!”** (real queue status, no invented ETA)
- Processing: **“The crew is working…”**
- Completed: **“The crew figured it out!”**
- Error: **“The trail got bumpy. Let's try again.”** with actual retry affordance
Use meaningful status and accessibility text; the playful copy must never conceal errors, long waits, or unavailability.

## Core screens
### 1. Welcome and chat — THE MAIN PRODUCT
- Header: NDCJF wordmark, tiny network pulse and contribution status, map access, settings.
- Fox scout prominently greets on empty state; shrinks to small avatar beside messages after first exchange.
- One large readable chat composer; typing usable during probing/download. No Light/Heavy switch or 'send to crew' workflow button.
- Chat messages conventional and readable; whimsical UI is framing, not a replacement for usable text.
- Inline crew-job card for queued/processing/completed results; fox performs whistle/map/celebration microanimations on actual state changes.
- Mobile-first, responsive desktop. Avoid a giant mascot blocking conversation or keyboard.

### 2. Contribution onboarding — JOIN THE CREW
- Network inference requires verified meaningful contribution. Explicit consent before downloading weights or using device compute; show resources and user control.
- 'Join the Crew' action starts device compatibility/capability preflight, then conservative task assignment, incremental model-shard download, validation and real useful-work verification.
- Fast preflight before huge download: backend, bounded memory allocation, tiny compute test, prior device failures. Avoid repeated 90%-download crashes; retain verified downloaded shards. Device fingerprint is not a substitute for measuring memory.
- Show truthful step states: checking gear -> packing supplies (download progress in bytes) -> trying a small task -> ready to help -> actively helping. Use scout packing a satchel/setting out on a trail as optional animation.
- Real device controls: pause, stop, battery/thermal and network limits, wake lock where supported. Do not promise iOS background compute.
- If not contributing, clearly distinguish local-only capability from unavailable network access; never silently consume network resources without eligibility.

### 3. Network map — THE NEIGHBORHOOD / THE FRONTIER
- Prominent discoverable live world map (interactive zoom/pan if mapping library permits) with whimsical cartography, region clusters, friendly house/camp/tent icons, and approximate visual connections representing real network relationships where grounded.
- Regions show aggregate online, eligible/available, and actively computing contributors; verified completed jobs/tokens only if tracked. All metrics from real backend with freshness timestamp. Show unavailable state when telemetry absent, and clearly marked mock data in dev/demo.
- **Privacy:** no precise device coordinates, IPs, identities, or prompt contents. Aggregate to coarse region and enforce minimum cluster thresholds; do not reveal individual households. Approximate/randomized map locations within region; map lines must not imply actual P2P routes unless true.
- Map should feel like discovering a growing settlement; network-wide milestones and geographic badges optional only if data real. Accessibility: list/table equivalent for map.

### 4. My gear / device contribution
- Friendly illustrated device cards with actual device name when detectable, assigned workload (experts/layers or lightweight shared tasks), real contribution and performance, available/active/paused state, data downloaded, and error details.
- Explain useful work for phones: routing, small-model shared inference, verification, drafting, etc., **only when genuinely scheduled and useful**. A private local 7B session is not network contribution.
- Credit/fair-use ledger based on verified useful work; do not promise specific conversion ratios before designed/tested. No cryptocurrency required.

### 5. Community achievements (secondary)
- Friendly competition, region milestones, 'crew helped solve X jobs' counters, playful badges; no artificial engagement chores, manufactured stats, or pressure to leave phones awake. Focus on cooperation, not leaderboard abuse.

### 6. Settings / alternate visual theme
- Default: full-color Scout/Frontier. Secondary optional: clean monochrome, same behaviors and state machine. Theme persistence, accessibility contrast, reduced motion, notification and compute permissions, privacy.

## Suggested visual design tokens (starting points, not mandatory final)
Cream #FFF1D4; fox orange #F47A27; forest green #2D7B4C; mustard #F6C84A; sky blue #63B9E7; coral #F58E89; ink #202020; white #FFFFFF. Chunky 2-3px dark borders, rounded 12-20px corners, bold retro display type for headings and clean sans-serif for chat paragraphs. Test contrast rather than assuming all combinations pass. Use textured backgrounds sparingly to protect readability.

## Engineering state model
Device: not_joined -> probing -> assigned -> downloading -> validating -> eligible -> available/active -> paused/error. Preserve cache through failures. Chat: composing -> local_processing -> crew_queued -> crew_processing -> completed/failed/cancelled. Jobs have conversation_id, context_version, job_id, backend provenance, timestamps; new user information can revise/cancel queued work when supported. Use feature flags for unimplemented distributed model. Distinguish network online, available, active and verified work. Do not fake live activity.

## Implementation instructions for Claude Code
1. Inspect actual repository/frontend stack and preserve working inference components.
2. Treat this document as current source of truth; use previous UI spec only for compatible technical details.
3. Build a mobile-first polished visual prototype with the supplied selected fox character sheet as reference. Use real asset or responsibly cut/reillustrate expressions into distinct production assets; the character sheet itself contains multiple poses and labels and is NOT suitable as a single mascot icon.
4. Implement chat-first flow and **automatic** local-to-network routing; when backend missing, use explicit DEMO fixtures and a mocked event adapter with visible 'Demo' marking.
5. Implement discoverable live map with privacy aggregation, graceful no-data view, and accessible list fallback.
6. Implement truthful contribution preflight/progress/eligibility UI and state machine; avoid downloading huge weights as a capability test.
7. Add responsive/accessibility/reduced-motion tests, screenshot the welcome/chat, join flow, map, and device screens, and report actual integration gaps.

## Acceptance checklist
- No Light/Heavy selector, manual submission workflow, or forced clarification interview.
- One mascot-driven assistant handles automatic batching and crew escalation.
- Selected **second full-color fox scout character design** is the primary visual reference.
- Live map is a first-class screen, private by default, truthful when no telemetry.
- Contribution is required for shared network access and verified as useful work.
- Chat remains usable during device onboarding; cached shards survive assignment failure.
- UI is fun and bold without sacrificing legibility, accessibility, or performance.
- No fictitious device count, job progress, inference capability, or claim that 235B is already running.
