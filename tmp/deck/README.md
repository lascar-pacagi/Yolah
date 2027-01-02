# Deck builder: 115 cards and the cluster campaign

v3 brings together:
- the prototype of `~/tmp/yolah_deck` (cards 1–30);
- Gemini's cards (31–46);
- Astra's cards (47–56, without the duplicates Herse, Balayage and Astra's Riposte);
- four new families:
  - Embargo (57–61);
  - restrictions of movement (62–66);
  - Abnégation (67–69);
  - objectives (70–77);
  - Roi (78–81), Zone interdite (82–85), Fraternité (86–88), Cadrans (89–92), Joker (93–94), Échange (95–96), counters by category (97–102), Blindage (103–109), Rempart (110–111), Bélier (112–113), Percée (114), Explosion (115).

`deck.cpp` is compiled with the engine's sources of this repository, which it does not modify (`build.sh`).
With `--eval nnue`, it uses dev's network, `models/nnue_persp_k8_them_g046_qat_ib4f_ref2u_az20_distill.quantized.txt` (the file of `config/search_study/dev_u29.cfg`).
Run the commands from `tmp/deck`.

## Commands

    ./build.sh                                  (ARCH=x86-64-v3 on the cluster)
    ./deck list
    ./deck check --n 3000                       random games: 4 pieces a side, an end
    ./deck game --black 50,57 --white 11,77 --depth 3 --card-plies 3 --eval nnue
    ./deck solo --cards 1,2 --n 100 --depth 3 --card-plies 3 --eval nnue
    ./deck duel --a 28 --b 11 ...
    ./deck duel --a 11,105 --b 98 --hidden 1    hidden hands
    ./deck evalduel --n 100 --depth 3           network against heuristic, no card

## The AI

The AI is an alpha-beta search at fixed depth. Its leaves are valued with:
- with `--eval nnue`, dev's network: a value in [−1, 1], counted as 4 points per unit (it does not see the score); otherwise, the minimax heuristic;
- 1 point = 1000;
- the cards in hand: 0.5 point each (`--reserve`), or per card with `--profile c:r0:slope,...`: max(0, r0 + slope × (free squares − 20) / 36) points, so that a positive slope keeps the card for the end of the game. The cards of a hidden hand count `--reserve` each;
- the progress towards the objectives.

At equal depth, the network wins 97 % of its games against the heuristic (`evalduel`, 200 games, depths 2 and 3).

The cards can be played from the first move; choosing the moment is part of the player's skill. `--threshold N` only limits the AI: it plays cards when at most N squares are free (28 in phases a to b3). A side with no slide may pass even with cards in hand. In a search with hidden hands, the permanent objectives of the opponent give no points until they are revealed. `--dump file` adds a line per opening of a duel (seed, gain, win, card played) for paired comparisons.

The engine's move list holds at most 75 moves; a card played early can give a side more. The heuristic, which lists them, is then replaced by the mobility difference (the network does not list moves).

## The new rules

**Embargo.** After the slide, during the opponent's next N turns, the opponent is penalised for playing a card. The penalty is one of:
- 2 points to us;
- no card can be played at all;
- the turn after its card is lost.

**Tour / Fou / Lenteur.** After the slide, for N turns, the slides of the opponent (or of both sides) are limited:
- Tour: orthogonal directions only;
- Fou: diagonal directions only;
- Lenteur: at most 2 squares.

Jumps are not limited. A pass caused by a restriction does not count towards the end of the game.

**Abnégation (k).** Before the slide, one of our pieces gives k of its free neighbours: they are closed. In exchange, k holes next to our other pieces are opened. The number of free squares stays the same.

**Squares chosen one by one.** For Cibles, Zone interdite and Abnégation, `mctsgemini` and `mctsgemini2` choose the squares one after the other, each choice a node of the tree: every set of squares can be played. The alpha-beta and the first MCTS (`mcts`) keep the limits of the campaigns before 30 December 2026: the zones come from the 6 squares best for the heuristic, and it picks the squares of Abnégation. In the random games of `mctsgemini`, the squares of Cibles and of a Zone interdite are drawn at random; those of Abnégation are the best ones by the moves they leave: with random ones, keeping the card looked bad, and the search played it too early (Abnégation (2) against Cage, 1 000 iterations, 240 games: 39 % of wins, 61 % with this).

**Objectives.** Reaching an objective gives 2 points (`--bonus`). There are two kinds:
- permanent: active from the start, never played;
- declared: played as a card, after the slide.

| Objective | Reached when |
|---|---|
| Alignement | 3 of our pieces are on one line, file or diagonal |
| Geôlier | an enemy piece has no free neighbour left after our action |
| Territoire | a region of 8 free squares touches our pieces and no enemy piece |
| Dernier mot | we play the last action of the game |
| Cibles | two free squares are chosen when the card is played; a piece of ours has stood on each |

**Roi.** After the slide, an enemy piece is designated: one with 1 or 2 free neighbours (78, 79), or with 3 or more (80, 81). If it has no free neighbour left after any action during the opponent's next 3 or 5 turns, the game ends and we win (the score difference counts as at least +1). The piece is followed when it moves. The hunt ends if it cannot be followed (several enemy pieces moved, as after a Machine).

**Zone interdite.** Before the slide, 2 or 3 free squares are chosen among those the opponent reaches. During the opponent's next 3 or 5 turns, its pieces can neither stop on them nor cross them, and its cards cannot touch them. A pass caused by the zone does not count towards the end of the game. Our own piece may stop on one of them: the zone then has one square less.

**Fraternité (permanent objectives).** Reached when one of our actions forms a group of 2, 3 or 4 touching pieces (horizontally, vertically or diagonally): 1, 2 or 3 points. At the start, d5-e4 and d4-e5 already touch: a group present before the action does not count.

**Cadrans.** After the slide, two of the four quarters (a1-d4, e1-h4, a5-d8, e5-h8; any pair) stay active for 3 or 5 turns, for both sides (89, 90) or the opponent alone (91, 92). The restricted side's pieces in the inactive quarters cannot move, its slides stay inside the active quarters, and its cards cannot touch the inactive ones. A pass caused by the restriction does not count towards the end of the game.

**Joker.** Played as a card of the opponent (93: a card it has already played; 94: a card still in its hand), with that card's rules. Only the Joker leaves our hand. Against an empty hand it is worth nothing: it is measured in phase b, with the counters.

**Échange.** Instead of the move, we slide an enemy piece; the opponent's next turn is a slide of one of our pieces, with no card. The point of each of these two slides goes to the piece's side (95) or to the side that plays it (96).

**One card a turn, then a rest.** After a card, a side plays no card at its next turn. The counters (Annulation, Réparation, Riposte, Contre-terrain, Sanction, 97–102, or a Joker that copies one) escape this rule: they can be played during the rest, and ask for none after them. A counter can therefore be countered. Under an Embargo that forbids the cards, only Libération can be played. These rules date from 30 December 2026: the campaigns before them let no counter be played during the rest, lost the turn of a counter stopped by a Blindage, and forbade Libération too.

**Counters by category.** Played after an enemy card (Libération: while an effect is on us), then an ordinary slide:

| Card | Against | Effect |
|---|---|---|
| Rappel | a special move (1–6, 20, 21, 24, 25, 34, 47) | the enemy piece goes back to its square, its arrival becomes a hole; +1 point |
| Maçon | a card that closed squares | those squares are free again, then a free square next to an enemy piece is closed |
| Éboulement | a card that opened holes | those still free are closed again |
| Ancrage | a card that moved our pieces (16–18, 39, 112–113) | our pieces go back (an enemy piece on their square takes the square ours leaves); +1 point |
| Libération | Embargo, restrictions, Zone interdite, Cadrans, Roi, Sommation, Bouclier | all lifted |
| Sabotage | an enemy objective not reached | cancelled |

Maçon and Éboulement look at the squares the card changed: a card that moves a hole can be answered by both. Givre cannot be answered: its pass comes before any card.

**Blindage.** Kept in hand, never played. The first counter the opponent plays against us fails: its card and the Blindage are spent, and the opponent goes on with its turn: another counter, or an ordinary action (no other card). Blindage (103) stops any counter (Annulation, Réparation, Riposte, Contre-terrain, Sanction, 97–102); the other six stop only the counter of their category (104 Rappel, 105 Maçon, 106 Éboulement, 107 Ancrage, 108 Libération, 109 Sabotage). A Blindage cannot be countered. Against a deck without counters it is worth nothing: it is a bet on the opponent's deck.

**Rempart and Bélier.** Rempart (110, 111): a slide of 2 to 3 (or 4) squares; the squares crossed become holes, so with the departure the slide leaves a line of holes behind the piece, and each of them gives a point (with the slide's, 2 to 3 or 4 points). Bélier (112, 113): after the slide, an enemy piece next to the arrival square is pushed away from it, in the line from the arrival to that piece, up to the last free square before an edge, a hole or a piece; the square it leaves stays free (112) or becomes a hole (113). It must move at least one square. Only the slide gives its point.

The first versions lost points or were rarely played (500 openings, depth 3): Rempart, with no point for the holes, −0.14 ± 0.10; Bélier, pushing only along the slide, +0.13 ± 0.07, played 10 %. With these rules: Rempart +0.51 (3 squares) and +0.61 (4), played 82 %; Bélier +0.62, played 43 %, and +0.89 with the hole.

**Percée and Explosion.** Percée (114), instead of the slide: a piece goes in a straight line through holes and free squares, crossing at least one hole, and stops where the player chooses, before a piece or at the edge; the holes crossed and the arrival square are free again. Explosion (115), before the move: if none of the 8 squares around one of our pieces holds a piece, all the holes around it are free again.

## Hidden hands

The decks are built without seeing the opponent's. The cards are revealed when they are played (the number of cards in hand is known).

With `--hidden 1`, each side searches without seeing the opponent's hand. In its search, the opponent plays no card, and its Blindage and permanent objectives are unknown until they act. The action chosen is then played in the real game, where a counter may meet a Blindage.

Without the option, each side sees both hands. It never plays a counter against a Blindage, so the Blindage is never triggered. Phases a, b and b2 are played this way; b3, c and d with hidden hands.

The effects of the other cards are in `deck.cpp`, in `Gen::card`, each with its comment.

## The campaign (`cluster/`)

On the cluster, `git pull` the repository. Then, from a login node, in `tmp/deck`:

    bash cluster/run.sh submit a       # 216 tasks: each card alone (not the Blindages), depths 3 and 4, 1000 openings × 2 colours
    bash cluster/run.sh submit ar      # 216 tasks: the same at depth 3, a card in hand worth 0 and 1 point to the AI
    bash cluster/run.sh submit tp      # 498 tasks, cards from the first move: 83 cards × 6 timing profiles, depth 3,
                                       # 200 openings (seed 101), a few minutes each
    bash cluster/run.sh submit tpb     # (after tp) 83 tasks: the profile chosen for each card, depth 4, 500 other openings
    bash cluster/run.sh submit b       # 78 tasks: 10 counters, 2 Jokers and the empty hand against 6 big cards, depth 3
    bash cluster/run.sh submit b2      # 66 tasks: each counter by category against its category and one card outside it,
                                       # the empty hand and Annulation against the same cards
    bash cluster/run.sh submit b3      # 33 tasks, hidden hands: a card alone and with its Blindage (or the generic one)
                                       # against the counter of its category, and against an empty hand
    bash cluster/run.sh status
    bash cluster/run.sh resubmit a     # the lost tasks (time limit, node failure)
    python3 cluster/bilan.py > cluster/bilan.md

Cards added later: `python3 cluster/plan.py <phase>` appends their tasks after those already listed (the ids do not change), then `bash cluster/run.sh resubmit <phase>` submits only the tasks neither done nor queued.

The AI values a card still in hand at 0.5 point (`--reserve`), which decides when it plays it. The best moment differs from card to card: measured locally (500 openings, depth 3), Météores gains +4.0 with a reserve of 0 and +3.3 with 1, Percée +2.8 and +3.6. Phase ar measures every card with 0 and 1.

**Timing.** The rules let a card be played from the first move; choosing the moment is the player's skill, so a card is priced on its value when played at a good moment. Phases a to b3 let the AI play cards only when at most 28 squares are free, which undervalues the cards of the opening (Sillage +0.43 at 28, +0.99 at 40) and hides the AI's timing mistakes (allowed from the start, Pont falls to +1.4 because it is spent at once). Phase tp gives each card kept in hand six timing profiles, the value of the card in hand being max(0, r0 + slope × (free squares − 20) / 36) points: (r0, slope) = (0, 0), (0.5, 0), (1, 0), (0.5, 2.5), (0.5, 5), (0.5, 10). Locally (200 openings, depth 3), the slope 5 brings Pont from +1.36 to +3.06 and Saut libre from +2.73 to +3.92. The profile with the best wins is kept if its paired difference with the common one (0.5, 0) is significant over the openings (each task writes them in `results/<phase>/<id>.tsv`), else the common one. Phase tpb then measures that profile at depth 4 on other openings, so that the choice does not inflate the gain that sets the price. The counters, Jokers and Blindages (their moment is the opponent's card) and the permanent objectives (never in hand) are not timed.

**The pilot of the duels.** Before a campaign of duels (a card against a card, then hands of several cards), each change of the AI is measured alone against the current AI. Options (off by default: the earlier phases are unchanged):
- `--king-eval 0..3`: Roi in the evaluation; 0 the current 4000/liberties, 1 none, 2 bounded (1.4 points at 1 liberty) and scaled by the turns left, 3 the same with the liberties after the hunted piece's best escape when its side is to move;
- `--seek pts`: a card in hand is worth up to `pts` more when it can be played with its effect now (half when one slide prepares it), for Refoulement, Aspiration and Explosion; Fraternité gains a step per piece added to the group;
- `--react 1`: at a leaf right after an opponent's card, a side holding a counter or Machine gets one more half-move (every legal action, each valued statically); it never fires in hidden hands, where the opponent plays no card in the search;
- `--pimc K --prior list`: hidden hands, K hands of the opponent's public size drawn from `list` (minus the cards it has played), the same for every action; the 8 best actions by static value (`--pimc-top`) valued in each, the opponent playing its cards; the best mean is played. Nothing depends on the real hidden hand but its size;
- `--split-tie 1`: the two colours of an opening break ties with different seeds (a hand against itself no longer replays one game twice);
- `--games file`: one line per game (seed, hands, colour, result, margin, end, actions, cards played with their action, nodes, extended leaves, ms); `run.sh` writes `results/<phase>/<id>.games`.

`./deck selftest` checks them: the hidden-hand decision does not depend on the hidden card, `--react` fires in visible hands only, no card on the turn after a card, "playable now" for Refoulement and Aspiration equals the generator, `--king-eval 3` never above 2.

    python3 cluster/plan.py pilot      # 100 tasks, 32 openings × 2 colours, depths 3 and 4:
                                       # R Roi (4 settings), S --seek (0, 0.5, 1) on 6 cards,
                                       # X --react (0, 1) and P --pimc (0, 4) on 5 pairs, the same openings
    bash cluster/run.sh submit pilot
    python3 cluster/bilan.py           # section "Pilote": paired differences with each baseline, visible against hidden

The Joker 94 reads the opponent's hand to choose its copy, even in hidden hands: its rule there is not fixed, and it is not in the pilot.

**Duels with the MCTS (phase m).** With `--mcts N`, the AI is an information set MCTS (`mcts_search`): N iterations a move, each in one possible world (visible hands: the real ones; hidden hands: the opponent's hand drawn among `--prior`, minus the cards it has played, of its public size), then ordinary slides at random to the end; a game is worth 1, 0.5 or 0, and the most visited action is played. Every legal action is in the tree (no cap: `--kc` and `--ke` default to 0 with `--mcts`; no progressive widening). An action is split into successive decisions: the card (and a Joker's copy), x, y, the square left, the square reached. So a node has a few dozen children even when a card has thousands of actions (counted on random positions: Météores 9 100 on average, up to 78 500; Glissement 4 900; Pont 1 600; most cards fewer than 170). For the cards played before the move (Météores, Glissement, Pont, Cage...), the slides of an effect are generated only once the tree chooses it. The actions of a node visited again are kept (`--mcts-mem` MB a tree). Every card then costs the same: about 5 µs an iteration locally, so 100 000 iterations ≈ 0.55 s a move.

`./deck selftest` also checks that the MCTS's decision in hidden hands does not depend on the hidden card, and that the lazy generation gives exactly the actions and positions of the full one.

    python3 cluster/plan.py m          # 118 tasks: the 5 886 pairs of 108 cards and the empty hand (no Blindages),
                                       # one card each, 8 openings × 2 colours (the same for every pair),
                                       # visible (mv_*) and hidden (mh_*) hands, 100 pairs a task
    bash cluster/run.sh submit m       # 16 GB a task (MEM_M), 24 h at most
    python3 cluster/bilan.py           # section "Duels avec le MCTS": Bradley-Terry strength of each card
                                       # (Elo above the empty hand), visible and hidden, and the score

In phase m, Cibles (77) and the Zones interdites (82-85) could not be played: with no limit (`--ke 0`), they had no action at all. The fault is fixed (`selftest` checks it), and phase m2 plays their duels again:

    python3 cluster/plan.py m2         # 22 tasks: the 530 pairs with one of these 5 cards, the same openings
    bash cluster/run.sh submit m2
    python3 cluster/bilan.py           # takes these duels from m2, the others from m

**Which AI measures the cards (phase ai).** Mode `match` opposes two AIs, one per side, at the same time a move, with the same cards on both sides: `--ai-a "mctsnet,ms=500,puct=0.7" --ai-b "ab,ms=500" --hands "0;11;50,36"`. The AIs (the options are listed at `Player` in `deck.cpp`):
- `ab`: the alpha-beta with the network, deeper and deeper until the time is over;
- `mcts`: the MCTS of phase m. Its random end of the game only slides: a card still in hand is worth nothing there;
- `mctscards`: the same, the random end plays the cards too;
- `mctsgemini` (`mcts_gemini.inc`): the same idea as `mctsguide`, three times faster and stronger: a card's actions generated only when it is chosen, the slide that goes with a card ranked too, ties drawn at random. Its `card_legal` repeats the conditions of each card: a rule changed in `Gen` must be changed there too (the selftest compares them);
- `mctsgemini2`: the same, corrected. `mctsgemini` gives half of its search to the cards at every move and plays them too early (median ply 9 against 21 in small trials). Here the cards get their number over the moves left, between `share` (0.15) and one half; the random ends keep the cards during an Embargo; the choice between a card and no card goes to the most visited (`share=0.5` leaves only these last two);
- `mctsguide`: the same, its slides drawn in proportion to their strength (`guide.inc`, fitted by `cluster/fit_guide.py` on the moves of `ab`);
- `mctsnet`: no random end, the leaves are valued by the network (`net_result`, scale fitted with mode `calib`);
- `mctsmix`: the mean of both.

With `puct=P`, the tree visits the strong slides first (the same ranking) instead of trying every action once. The choice of the card is a decision of its own, half for "no card", half shared by the cards: a card with thousands of actions weighs no more than another.

    python3 cluster/plan.py ai         # 9 matches of 832 games: no card and 24 random hands of 3, 16 openings, both colours
    bash cluster/run.sh submit ai      # some 45 minutes a match, 3 hours at 2 s a move
    python3 cluster/bilan.py           # last section

**The corrected AI against the one of phase decks (phase ai2).** At the 20 000 iterations that measure the cards, with four values of `share`, on 500 random hands of 2 to 5 cards (the Rois 78 and 79 left out), each with its own opening and the same on both sides:

    python3 cluster/plan.py ai2        # 6 matches of 1000 games, in 24 tasks
    bash cluster/run.sh submit ai2     # some 35 minutes a task
    python3 cluster/bilan.py           # last section

**The strength of the cards (phase decks).** Random visible hands of 2 to 5 cards, the same AI on both sides, each pair of hands played twice with the hands exchanged. The AI is `mctsgemini`, not the strongest one: it plays its simulations to the end, cards included, so that no evaluation gives an opinion on the cards (the card and its squares are drawn uniformly; only the slides are ranked, alone or with a card). Two families are still narrowed by the generator, which ranks their squares by the moves they leave: Abnégation, and the Zones interdites (among 6 squares). `cluster/strength.py` then fits the strength of each card, the other cards of both hands taken into account, and gives a price, a check that the strengths add up, and the pairs of cards to look at.

    python3 cluster/plan.py decks      # 40 tasks, 200 000 games, 20 000 iterations a move (DECKS_AI): some 10 s a game and thread locally
    bash cluster/run.sh submit decks
    python3 cluster/strength.py decks > cluster/strength.md

Phase `decks2` plays the same games with the corrected AI: `mctsgemini` plays its cards too early, which lowers the cards that gain by waiting. Phase ai2 gave `mctsgemini2` 66.8 % ± 2.7 of 1000 games against it (+121 Elo). Its `share` stays at 0.15: 0.05 is not measurably better (51.7 % ± 2.7 against 0.15), 0.3 is worse (45.0 %), and with 0.5 the whole gain is lost (49.5 % against `mctsgemini`). The openings and the hands are those of phase decks, but for the Rois 78 and 79 (`--ban 78,79`), removed from the game and replaced by another card.

    python3 cluster/plan.py decks2
    bash cluster/run.sh submit decks2  # 40 tasks, 9 to 15 hours each
    python3 cluster/strength.py decks2 > cluster/strength2.md

**Two value models on drafted hands (phase draft).** Two models of the chances of a hand against another, fitted on the games of decks2, agree on random hands and disagree on the hands of simulated drafts. `cluster/draft_hands.tsv` holds 24 pairs of hands with the two predictions, written before any game: the 8 largest disagreements, 8 of about 12.5 points, and 8 controls on Cadrans 92, alone or with its Blindage. Each pair of hands is played on 128 new openings, with both colours (`--hand-a`, `--hand-b`).

    python3 cluster/plan.py draft
    bash cluster/run.sh submit draft   # 24 tasks of 256 games, under an hour each; 3 to 15 hours for the three with Cibles
    python3 cluster/draft.py           # the scores, and the squared errors of the two models compared by opening

**The counters of the random games (phase ai3).** In the random games that end an iteration, a counter with a target is played one time in two: an arbitrary figure. Learning its chance during the search, for each side and each counter, from the games where it was played and those where it was kept, makes the AI weaker: 44.4 % ± 1.4 of 4000 games (−39 Elo), on 2000 hands that hold one or two counters and their targets. So the one time in two stays. Both versions are in commit 380644b (`CounterGames`; `ctr=0`: one time in two), the only one that can play this phase again; `python3 cluster/bilan.py` gives the result, in its last table.

**Longer thinking (phases conv, decks3, pilot3 and drafts).** The real games are now played at 100 000 iterations a move instead of 20 000.

1. **conv**: does it change anything? The 24 pairs of hands of phase draft, on the same openings, at 1000, 5000, 20 000 and 100 000 iterations a move, with the rules of today.
2. **decks3**: the strength of the cards again. Random hands of 2 to 5 cards, drawn with no look at the prices: the new prices must not depend on the old ones. These are the first 40 000 games of decks2, same hands and openings: what changes comes from the rules (counters, Blindages, Zone interdite, Abnégation) and from the thinking. About ± 13 Elo a card.
3. **drafts**: `draft.inc` chooses the cards with no learned strength: whole games between all the affordable cards, few iterations a move at first; the weaker cards go to a reserve, tried again one time in five; then half the games at twice the iterations, and so on, down to 8 finalists. Here from 200 to 3200 iterations a move, 9600 games at the first round: twenty times the default settings. Then 16 real games, 8 openings with both colours. 30 points and 5 cards at most, at the prices of decks3. 1536 drafts of two kinds (`DRAFTS` in `plan.py`):
   - **dealt** (1152): the first card of each player is dealt at random, from a shuffled pack, so that each card comes about 20 times (`--random-first 1`). Both are seen, and the choices start at the second card, with the 9600 games. The score of the hands built around a card says whether its price is right: 50 % if it is.
   - **free** (384): every card is chosen.

**pilot3** plays 8 drafts of each kind first, at the old prices, to know what a draft costs.

    ./deck draft --n 1 --threads 1 --draft-games 200 --levels 3 --rounds 0 --tell 1   # one draft, told turn by turn
    bash cluster/run.sh submit conv      # 96 tasks
    bash cluster/run.sh submit decks3    # 80 tasks
    bash cluster/run.sh submit pilot3    # 2 tasks
    python3 cluster/conv.py
    python3 cluster/drafts.py pilot3     # and the lines "s a draft" of cluster/results/pilot3/*.txt
    python3 cluster/strength.py decks3 --prices cluster/draft_prices3.tsv > cluster/strength3.md
    bash cluster/run.sh submit drafts    # 96 tasks; refused before the line above
    python3 cluster/drafts.py            # the cards above 50 % are too cheap, those below too dear

On 200 000 made-up games with known strengths, the fit finds them within 4 Elo (rms), and the planted pair comes first.

Mode `pairs` plays many duels in one run, all their games shared by the threads: `--pairs "k:a-b,..."` (a, b: one card each, 0 for an empty hand).

Once a and b are done:

    python3 cluster/plan.py prices     # price = 2 × gain at depth 4 (tpb if measured, else a), at least 1;
                                       # counters: their gain in b;
                                       # Blindage: a quarter of its gain against the counter (a category: an eighth)
    bash cluster/run.sh submit c       # pairs (interactions), small cards against a big one at equal price
    bash cluster/run.sh submit d       # tournaments of 12 decks at budgets 4, 8 and 12

Each task:
- compiles the prototype for its node;
- runs on 8 cores;
- writes `cluster/results/<phase>/<id>.txt`, which ends with `# STATUS=OK`.

The nodes `crn02-07` and `crn13-15` are excluded.

Measured locally (8 cores, network), for 1000 openings:
- about 8 minutes per task at depth 3;
- about 30 to 60 minutes at depth 4;
- Glissement, Pont and Abnégation are the slowest cards.
