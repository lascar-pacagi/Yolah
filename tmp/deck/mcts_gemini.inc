// ─── MCTS Gemini (mctsgemini) ───────────────────────────────────────────────
// Included in deck.cpp right after mcts_search.
// Constraints respected:
//   1. Simulations play out to the end (no NNUE / leaf heuristic).
//   2. Cards are ordinary actions in the tree and playouts.
//   3. Zero card-specific prior or value table.
//   4. Slides (both ordinary and inside cards) are weighted by GUIDE.
//   5. A card with thousands of actions gets the same lv=0 prior as any other.
//   6. An inapplicable counter is never played (in tree or playouts).
// Thread-safe (no shared mutable global state) and reproducible for (seed, it=N).

namespace mcts_gem {

// Fast, accurate expf for x <= 0 (relative error < 2e-4 on [-16, 0], 0 below -16).
inline float fast_expf(float x) {
    if (x < -16.0f) return 0.0f;
    float t = x * 1.44269504f;
    int k = int(std::floor(t));
    float f = t - float(k);
    float p = (((0.00961813f * f + 0.05550411f) * f + 0.24022651f) * f + 0.69314718f) * f + 1.0f;
    uint32_t bits = uint32_t(k + 127) << 23;
    float scale;
    std::memcpy(&scale, &bits, 4);
    return scale * p;
}

// Compact action key for tree levels:
//   - Level 0: card * 256 + copy (0 = NONE)
//   - For with_slide / own-piece-move cards (non-lazy): [card_key, a, b, x, y]
//     so GUIDE guides the slide (a, b) before branching into post-slide (x, y).
//   - For before_move (lazy), ECHANGE, and parameter-only cards: [card_key, x, y, a, b].
//   - For the cards by_squares: a node per square chosen (Gen::options), then [a, b].
// Also fixes two act_of collisions in deck.cpp without modifying Gen:
//   - SABOTAGE: encodes the cancelled enemy objective bit in x.
//   - JOKER + failed: keeps c.copy in level 0.
inline bool slide_first_card(int id) {
    switch (id) {
    case NONE:
    case SAUT_LIBRE: case CAVALIER: case FRANCHISSEMENT: case ANTIPODES: case FORAGE: case DOUBLE_PAS:
    case SILLAGE: case FLANC: case ECLIPSE: case SOURCE: case ECLUSE:
    case PERMUTATION: case REFOULEMENT: case ASPIRATION:
    case RICOCHET1: case RICOCHET2: case BOUCLIER1: case BOUCLIER2: case TELEPORT1: case TELEPORT2:
    case DECALAGE: case SAUT_AXE: case EMPREINTE: case OUVERTURE: case CHOC: case LEVITATION:
    case SANCTION: case SOMMATION: case TRAVERSEE: case GALERIE: case ACCELERATION:
    case EMBARGO4_PTS: case EMBARGO4_CARTE: case EMBARGO4_TOUR: case EMBARGO2_PTS: case EMBARGO6_PTS:
    case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR:
    case ALIGN_DECL: case GEOLIER_DECL: case TERRITOIRE_DECL:
    case ROI_PROCHE3: case ROI_PROCHE5: case ROI_LOIN3: case ROI_LOIN5:
    case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5:
    case LIBERATION: case SABOTAGE:
    case REMPART3: case REMPART4: case BELIER: case BELIER_TROU: case PERCEE:
        return true;
    default:
        return false;
    }
}

inline bool uses_own_move_guide(int id) {
    return id != ECHANGE_PROPRIO && id != ECHANGE_JOUEUR;
}

inline bool is_blindage(int c) { return c >= BLINDAGE && c <= BLINDAGE_OBJ; }

inline MAct act_of_gem(const Child& c, const St& parent) {
    int k0 = c.card * 256 + c.copy;
    if (c.failed) return {{k0, -2, -2, -2, -2}};
    int id = c.copy ? c.copy : c.card;
    int x = c.x, y = c.y;
    if (id == SABOTAGE) {
        int opp = 1 - parent.p.current_player();
        uint8_t diff = uint8_t(parent.obj[opp] ^ c.s.obj[opp]);
        if (diff) x = std::countr_zero(uint32_t(diff));
    }
    if (!c.lazy && slide_first_card(id)) return {{k0, c.a, c.b, x, y}};
    return {{k0, x, y, c.a, c.b}};
}

// Fast GUIDE evaluator: precomputes the a-only terms once per piece (<= 4) and
// caches the b-only terms once per destination square, identical to SlideFeatures.
struct FastGuide {
    uint64_t own, oth, fr, occ, oth_att[4];
    // Packed attack counts (three bit planes) and neighbours by urgency.
    uint64_t hits[3] = {}, urgency[3] = {};
    int n = 0;
    const float* gw;
    float a_score[64], b_score[64];
    uint64_t a_seen = 0, b_seen = 0;

    FastGuide(const Raw& r, int side) : own(r.pc[side]), oth(r.pc[1 - side]), fr(r.free()), occ(r.occ()) {
        gw = GUIDE[guide_phase(std::popcount(fr))];
        for (uint64_t b = oth; b && n < 4; b &= b - 1, n++) {
            int q = std::countr_zero(b);
            oth_att[n] = attacks_bb(Square(q), occ);
            uint64_t carry = hits[0] & oth_att[n];
            hits[0] ^= oth_att[n];
            hits[2] |= hits[1] & carry;
            hits[1] ^= carry;
            int k = std::popcount(AROUND8[q] & fr);
            if (k <= 3) urgency[std::max(k,1)-1] |= bit(q);
        }
    }
    float score(int a, int b) {
        if (!(a_seen & bit(a))) {
            a_seen |= bit(a);
            float f1 = float(std::popcount(attacks_bb(Square(a), occ) & fr));
            float f3 = float(std::popcount(AROUND8[a] & fr));
            float f9 = float(std::popcount(AROUND8[a] & oth));
            a_score[a] = gw[1] * f1 + gw[3] * f3 + gw[9] * f9;
        }
        if (!(b_seen & bit(b))) {
            b_seen |= bit(b);
            uint64_t fa = fr & ~bit(b);
            const int hit = int((hits[0] >> b) & 1) + 2 * int((hits[1] >> b) & 1)
                          + 4 * int((hits[2] >> b) & 1);
            const uint64_t near = AROUND8[b] & oth;
            const int tight = std::popcount(near) + 5 * std::popcount(near & urgency[0])
                            + 2 * std::popcount(near & urgency[1]) + std::popcount(near & urgency[2]);
            float f0 = float(std::popcount(attacks_bb(Square(b), occ) & fa));
            float f2 = float(std::popcount(AROUND8[b] & fa));
            float f5 = float(std::popcount(AROUND8[b] & oth));
            float f7_all = float(std::popcount(AROUND8[b] & own));
            float f8 = float(std::popcount(AROUND_R2[b] & fa));
            b_score[b] = gw[0] * f0 + gw[2] * f2 + gw[4] * float(hit) + gw[5] * f5 + gw[6] * float(tight)
                       + gw[7] * f7_all + gw[8] * f8;
        }
        return a_score[a] + b_score[b] - (((AROUND8[b] >> a) & 1) ? gw[7] : 0.0f);
    }
};

// Reconstruct the Raw board right before slide a -> b of a before_move card.
inline Raw raw_before_slide(const Child& c, int side) {
    Raw q(c.s.p);
    q.pc[side] ^= bit(c.a) | bit(c.b);
    q.hole &= ~bit(c.a);
    return q;
}

// Fast in-place ordinary slide (no card) for playouts: avoids copying St (224 B) and skips
// note_groups BFS when neither player holds a Fraternité objective.
inline void apply_plain_slide(St& s, int side, int a, int b) {
    s.p.play(Move(Square(a), Square(b)));
    if (s.king_turns[1 - side] && s.king[1 - side] == uint8_t(a)) s.king[1 - side] = uint8_t(b);
    if (s.shield_vs == side) { s.shield_vs = 2; s.shield = 0; }
    if (s.swap_vs == side) s.swap_vs = 2;
    if (s.forced_vs == side) { s.forced_vs = 2; s.forced_sq = 64; }
    s.rest[side] = 0;
    s.lastcard[side] = 0;
    s.passes = 0;
    s.last_actor = int8_t(side);
    if (s.emb_turns[side]) s.emb_turns[side]--;
    if (s.restr_turns[side] && --s.restr_turns[side] == 0) { s.dirs[side] = 255; s.maxlen[side] = 7; }
    if (s.zone_turns[side] && --s.zone_turns[side] == 0) s.zone[side] = 0;
    if (s.off_turns[side] && --s.off_turns[side] == 0) s.off[side] = 0;
    if (s.obj[side]) check_objectives(s, side);
    if ((s.obj[0] | s.obj[1]) & (O_FRAT2 | O_FRAT3 | O_FRAT4)) note_groups(s);
    if ((s.king_turns[0] | s.king_turns[1]) && s.hunt_won < 0) {
        uint64_t fr = s.p.free_squares();
        for (int t = 0; t < 2 && s.hunt_won < 0; t++) {
            if (!s.king_turns[t]) continue;
            if (s.king[t] >= 64 || !(s.p.bitboard(uint8_t(1 - t)) & bit(s.king[t]))) { s.king_turns[t] = 0; continue; }
            if (!(AROUND8[s.king[t]] & fr)) s.hunt_won = int8_t(t);
            else if (side == 1 - t && --s.king_turns[t] == 0) s.king[t] = 64;
        }
    }
}

// Fast exact helpers for checking whether a state has at least one legal slide.
inline int active_forced_raw(const St& s, const Raw& r, int side, uint64_t forbid) {
    if (s.forced_vs != side || s.forced_sq >= 64) return -1;
    int fs = s.forced_sq;
    if (!(r.pc[side] & bit(fs))) return -1;
    uint64_t occ = r.occ();
    for (int d = 0; d < 8; d++) {
        int f = fl(fs) + DF[d], k = rk(fs) + DR[d];
        if (on(f, k)) {
            int t = sqr(f, k);
            if (!(occ & bit(t)) && !(forbid & bit(t))) return fs;
        }
    }
    return -1;
}

inline bool has_slide_raw(const St& s, const Raw& r, int side, uint64_t off, uint64_t forbid) {
    uint64_t occ = r.occ();
    int fs = active_forced_raw(s, r, side, forbid);
    uint64_t pcs = ((fs >= 0) ? bit(fs) : r.pc[side]) & ~off;
    uint8_t dirs = s.dirs[side];
    if (dirs == 255) {
        uint64_t ok = (~occ) & ~forbid;
        for (uint64_t bb = pcs; bb; bb &= bb - 1)
            if (AROUND8[std::countr_zero(bb)] & ok) return true;
        return false;
    }
    for (uint64_t bb = pcs; bb; bb &= bb - 1) {
        int a = std::countr_zero(bb);
        for (int d = 0; d < 8; d++) {
            if (!(dirs >> d & 1)) continue;
            int f = fl(a) + DF[d], k = rk(a) + DR[d];
            if (on(f, k)) {
                int t = sqr(f, k);
                if (!(occ & bit(t)) && !(forbid & bit(t))) return true;
            }
        }
    }
    return false;
}

inline uint64_t first_slide_targets(const St& s, const Raw& r, int side, uint64_t off, uint64_t forbid) {
    uint64_t occ = r.occ(), mask = 0;
    int fs = active_forced_raw(s, r, side, forbid);
    uint64_t pcs = ((fs >= 0) ? bit(fs) : r.pc[side]) & ~off;
    uint8_t dirs = s.dirs[side];
    if (dirs == 255) {
        uint64_t ok = (~occ) & ~forbid;
        for (uint64_t bb = pcs; bb; bb &= bb - 1) mask |= AROUND8[std::countr_zero(bb)] & ok;
        return mask;
    }
    for (uint64_t bb = pcs; bb; bb &= bb - 1) {
        int a = std::countr_zero(bb);
        for (int d = 0; d < 8; d++) {
            if (!(dirs >> d & 1)) continue;
            int f = fl(a) + DF[d], k = rk(a) + DR[d];
            if (on(f, k)) {
                int t = sqr(f, k);
                if (!(occ & bit(t)) && !(forbid & bit(t))) mask |= bit(t);
            }
        }
    }
    return mask;
}

// Fast exact check: does Gen::card(c) produce at least one legal Child?
bool card_legal(const St& s, const Hist& h, int c, const Raw& r, int side, int opp,
                uint64_t off, uint64_t forbid, int fs, uint64_t first_steps, std::vector<Child>& scratch) {
    if (is_blindage(c) || permanent_objective(c)) return false;
    uint64_t fr = r.free(), occ = r.occ();
    bool has_sl = first_steps != 0;
    int n_steps = std::popcount(first_steps);
    auto ahead = [](int sq, int d, int n) { int f = fl(sq) + DF[d] * n, k = rk(sq) + DR[d] * n; return on(f, k) ? sqr(f, k) : -1; };
    switch (c) {
    case GIVRE: case BOUCLIER1: case BOUCLIER2:
    case EMBARGO4_PTS: case EMBARGO4_CARTE: case EMBARGO4_TOUR: case EMBARGO2_PTS: case EMBARGO6_PTS:
    case TOUR_ADV: case FOU_ADV: case TOUR_TOUS: case FOU_TOUS: case LENTEUR:
    case ALIGN_DECL: case GEOLIER_DECL: case TERRITOIRE_DECL:
    case CADRANS_TOUS3: case CADRANS_TOUS5: case CADRANS_ADV3: case CADRANS_ADV5:
        return has_sl;
    case ACCELERATION:
        return has_sl && (std::popcount(fr) % 2 == 0);
    case SANCTION:
        return s.lastcard[opp] != 0;
    case ZUGZWANG1: case ZUGZWANG0: case ATTENTE2:
        return fs < 0;
    case ATTENTE_PARITE:
        return fs < 0 && (std::popcount(fr) % 2 != 0);
    case TEMPO:
        return fs < 0 && (fr & ~forbid) != 0;
    case SABLIER: {
        if (fs >= 0) return false;
        uint64_t adj = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) adj |= AROUND8[std::countr_zero(bb)];
        return (r.hole & adj & ~forbid) != 0;
    }
    case SAUT_LIBRE:
        return (((fs >= 0 ? bit(fs) : r.pc[side]) & ~off) != 0) && ((fr & ~forbid) != 0);
    case METEORES: {
        uint64_t ok = fr & ~forbid;
        if (std::popcount(ok) < 2) return false;
        if (n_steps >= 3) return true;
        for (uint64_t t1 = ok; t1; t1 &= t1 - 1)
            for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                Raw q = r; q.hole |= (t1 & -t1) | (t2 & -t2);
                if (has_slide_raw(s, q, side, off, forbid)) return true;
            }
        return false;
    }
    case PONT: {
        uint64_t ok = r.hole & ~forbid;
        if (std::popcount(ok) < 2) return false;
        if (has_sl) return true;
        for (uint64_t t1 = ok; t1; t1 &= t1 - 1)
            for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                Raw q = r; q.hole &= ~((t1 & -t1) | (t2 & -t2));
                if (has_slide_raw(s, q, side, off, forbid)) return true;
            }
        return false;
    }
    case GLISSEMENT: {
        uint64_t hok = r.hole & ~forbid, fok = fr & ~forbid;
        if (!hok || !fok) return false;
        if (n_steps >= 2) return true;
        for (uint64_t t1 = hok; t1; t1 &= t1 - 1)
            for (uint64_t t2 = fok; t2; t2 &= t2 - 1) {
                Raw q = r; q.hole = (q.hole & ~(t1 & -t1)) | (t2 & -t2);
                if (has_slide_raw(s, q, side, off, forbid)) return true;
            }
        return false;
    }
    case ECLAT: {
        uint64_t ok = fr & ~forbid;
        if (!ok) return false;
        if (n_steps >= 2) return true;
        for (uint64_t t = ok; t; t &= t - 1) {
            Raw q = r; q.hole |= t & -t;
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case PASSERELLE: {
        uint64_t my_orth = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
            int p = std::countr_zero(bb);
            for (int d : {0, 2, 4, 6}) { int nb = ahead(p, d, 1); if (nb >= 0) my_orth |= bit(nb); }
        }
        uint64_t ok = r.hole & my_orth & ~forbid;
        if (!ok) return false;
        if (has_sl) return true;
        for (uint64_t t = ok; t; t &= t - 1) {
            Raw q = r; q.hole &= ~(t & -t);
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case PUITS: {
        uint64_t near = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
        uint64_t ok = r.hole & near & ~forbid;
        if (!ok) return false;
        if (has_sl) return true;
        for (uint64_t t = ok; t; t &= t - 1) {
            Raw q = r; q.hole &= ~(t & -t);
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case IMPACT: {
        uint64_t near = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
        uint64_t ok = fr & near & ~forbid;
        if (!ok) return false;
        if (n_steps >= 2) return true;
        for (uint64_t t = ok; t; t &= t - 1) {
            Raw q = r; q.hole |= t & -t;
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case ENTRAVE: {
        for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
            uint64_t lib_all = AROUND8[std::countr_zero(bb)] & fr;
            if (std::popcount(lib_all) < 3) continue;
            uint64_t lib = lib_all & ~forbid;
            if (std::popcount(lib) < 2) continue;
            if (n_steps >= 3) return true;
            for (uint64_t t1 = lib; t1; t1 &= t1 - 1)
                for (uint64_t t2 = t1 & (t1 - 1); t2; t2 &= t2 - 1) {
                    Raw q = r; q.hole |= (t1 & -t1) | (t2 & -t2);
                    if (has_slide_raw(s, q, side, off, forbid)) return true;
                }
        }
        return false;
    }
    case CLOISON: {
        uint64_t my_r2 = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) my_r2 |= AROUND_R2[std::countr_zero(bb)];
        uint64_t ok = fr & ~forbid;
        for (uint64_t t1 = ok; t1; t1 &= t1 - 1) {
            int x = std::countr_zero(t1);
            for (int d : {0, 2}) {
                int y = ahead(x, d, 1);
                if (y >= 0 && (ok & bit(y)) && ((bit(x) | bit(y)) & my_r2)) {
                    if (n_steps >= 3) return true;
                    Raw q = r; q.hole |= bit(x) | bit(y);
                    if (has_slide_raw(s, q, side, off, forbid)) return true;
                }
            }
        }
        return false;
    }
    case CIBLES: {
        if (!has_sl) return false;
        uint64_t att = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) att |= attacks_bb(Square(std::countr_zero(bb)), occ);
        return std::popcount(att & fr & ~forbid) >= 2;
    }
    case ZONE2_3: case ZONE2_5: case ZONE3_3: case ZONE3_5: {
        if (!has_sl) return false;
        return std::popcount(Gen(s, h, scratch).reach(opp)) >= squares_of(c);
    }
    case ABNEGATION2: case ABNEGATION3: case ABNEGATION_TOUT: {
        bool any = false;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
            int pce = std::countr_zero(bb);
            uint64_t others = 0;
            for (uint64_t o = r.pc[side] & ~bit(pce); o; o &= o - 1) others |= AROUND8[std::countr_zero(o)];
            if ((AROUND8[pce] & fr & ~forbid) && (others & r.hole & ~AROUND8[pce] & ~forbid)) { any = true; break; }
        }
        if (!any) return false;
        if (n_steps >= 2) return true;
        std::vector<int> pieces;
        Gen(s, h, scratch).options(c, Picks{}, pieces);
        return !pieces.empty();
    }
    case CAGE: case NASSE: {
        int lim = c == CAGE ? 4 : 2;
        for (uint64_t bb = r.pc[opp]; bb; bb &= bb - 1) {
            uint64_t lib = AROUND8[std::countr_zero(bb)] & fr;
            if (!lib || std::popcount(lib) > lim || (lib & forbid)) continue;
            Raw q = r; q.hole |= lib;
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case EXPLOSION: {
        uint64_t all = r.pc[0] | r.pc[1];
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
            uint64_t around = AROUND8[std::countr_zero(bb)];
            if (around & all) continue;
            uint64_t opened = around & r.hole;
            if (!opened || (opened & forbid)) continue;
            if (has_sl) return true;
            Raw q = r; q.hole &= ~opened;
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case MACHINE2: case MACHINE4: case ANNULATION: {
        int n = c == MACHINE4 ? 4 : 2;
        if (int(h.size()) < n || forbid) return false;
        if (c == ANNULATION && !s.lastcard[opp]) return false;
        const St& old = h[h.size() - n];
        if (old.p.current_player() != side) return false;
        return has_slide_raw(s, Raw(old.p), side, off, forbid);
    }
    case RIPOSTE: {
        if (!s.lastcard[opp]) return false;
        if (has_sl) return true;
        uint64_t adj = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) adj |= AROUND8[std::countr_zero(bb)];
        for (uint64_t t = r.hole & adj & ~forbid; t; t &= t - 1) {
            Raw q = r; q.hole &= ~(t & -t);
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case CONTRE_TERRAIN: {
        if (!s.lastcard[opp] || h.empty()) return false;
        uint64_t prev_hole = h.back().p.empty_bitboard();
        uint64_t added = r.hole & ~prev_hole, removed = prev_hole & fr;
        uint64_t changed = added | removed;
        if (!changed || (changed & forbid)) return false;
        Raw q = r; q.hole = (q.hole & ~added) | removed;
        return has_slide_raw(s, q, side, off, forbid);
    }
    case REPARATION: {
        if (!s.lastcard[opp] || h.empty()) return false;
        uint64_t ok = r.hole & ~h.back().p.empty_bitboard() & ~forbid;
        if (!ok) return false;
        if (has_sl) return true;
        for (uint64_t t = ok; t; t &= t - 1) {
            Raw q = r; q.hole &= ~(t & -t);
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case RAPPEL: {
        if (!s.lastcard[opp] || h.empty() || category(s.lastid[opp]) != CAT_MOVE) return false;
        const Raw prev(h.back().p);
        uint64_t gone = prev.pc[opp] & ~r.pc[opp], came = r.pc[opp] & ~prev.pc[opp];
        if (std::popcount(gone) != 1 || std::popcount(came) != 1 || ((gone | came) & forbid)) return false;
        Raw q = r; q.pc[opp] = (q.pc[opp] & ~came) | gone; q.hole = (q.hole & ~gone) | came;
        return has_slide_raw(s, q, side, off, forbid);
    }
    case MACON: {
        if (!s.lastcard[opp] || h.empty()) return false;
        const Raw prev(h.back().p);
        uint64_t gone = prev.pc[opp] & ~r.pc[opp];
        uint64_t closed = r.hole & ~prev.hole & ~gone & ~r.pc[0] & ~r.pc[1];
        if (!closed || (closed & forbid)) return false;
        Raw q0 = r; q0.hole &= ~closed;
        uint64_t near = 0;
        for (uint64_t bb = q0.pc[opp]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
        uint64_t cand = near & q0.free() & ~forbid;
        if (!cand) return has_slide_raw(s, q0, side, off, forbid);
        for (uint64_t t = cand; t; t &= t - 1) {
            Raw q = q0; q.hole |= t & -t;
            if (has_slide_raw(s, q, side, off, forbid)) return true;
        }
        return false;
    }
    case EBOULEMENT: {
        if (!s.lastcard[opp] || h.empty()) return false;
        const Raw prev(h.back().p);
        uint64_t opened = prev.hole & ~r.hole & fr;
        if (!opened || (opened & forbid)) return false;
        Raw q = r; q.hole |= opened;
        return has_slide_raw(s, q, side, off, forbid);
    }
    case ANCRAGE: {
        if (!s.lastcard[opp] || h.empty() || category(s.lastid[opp]) != CAT_PIECES) return false;
        const Raw prev(h.back().p);
        uint64_t was = prev.pc[side], now = r.pc[side];
        if (was == now) return false;
        uint64_t back = was & ~now, left = now & ~was;
        if (std::popcount(back) != std::popcount(left) || ((back | left) & forbid)) return false;
        Raw q = r;
        uint64_t displaced = q.pc[opp] & back;
        q.pc[side] = was; q.pc[opp] &= ~displaced;
        if (displaced) {
            uint64_t l = left;
            for (uint64_t d = displaced; d && l; d &= d - 1, l &= l - 1) q.pc[opp] |= l & -l;
        }
        q.hole &= ~back;
        return has_slide_raw(s, q, side, off, forbid);
    }
    case LIBERATION: {
        bool any = s.emb_turns[side] || s.restr_turns[side] || s.zone_turns[side] || s.off_turns[side]
                || s.king_turns[opp] || s.forced_vs == side || s.shield_vs == side;
        if (!any) return false;
        St free_s = s;
        free_s.dirs[side] = 255; free_s.maxlen[side] = 7;
        free_s.forced_vs = 2; free_s.forced_sq = 64;
        return has_slide_raw(free_s, r, side, 0, 0);
    }
    case SABOTAGE: {
        if (!has_sl) return false;
        uint8_t todo = s.obj[opp] & ~s.obj_done[opp];
        if (s.blind == opp) todo &= uint8_t(~s.perm[opp]);
        return todo != 0;
    }
    case TAQUIN: {
        uint64_t near = 0;
        for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) near |= AROUND8[std::countr_zero(bb)];
        for (uint64_t v = near & ~forbid & r.hole; v; v &= v - 1) {
            int x = std::countr_zero(v);
            uint64_t t = AROUND8[x] & near & fr & ~forbid;
            if (!t) continue;
            if (n_steps >= 2) return true;
            for (; t; t &= t - 1) {
                Raw q = r; q.hole = (q.hole ^ bit(x)) | (t & -t);
                if (has_slide_raw(s, q, side, off, forbid)) return true;
            }
        }
        return false;
    }
    default: {
        if (!has_sl && slide_first_card(c)
            && c != SAUT_LIBRE && c != CAVALIER && c != FRANCHISSEMENT && c != ANTIPODES
            && c != FORAGE && c != DOUBLE_PAS && c != RICOCHET1 && c != RICOCHET2
            && c != TELEPORT1 && c != TELEPORT2 && c != SAUT_AXE && c != TRAVERSEE && c != PERCEE)
            return false;
        scratch.clear();
        G_LAZY = true;
        { Gen g(s, h, scratch); g.card(uint8_t(c)); }
        G_LAZY = false;
        return !scratch.empty();
    }
    }
}

void legal_card_keys(const St& s, const Hist& h, std::vector<int>& keys, std::vector<Child>& scratch) {
    keys.clear();
    keys.push_back(0);   // NONE is always legal
    int side = s.p.current_player(), opp = 1 - side;
    if ((s.frozen & (1 << side)) || s.swap_vs == side) return;
    const Hand can = allowed(s, side), hand = s.hand[side] & (can | JOKERS);
    if (!hand || free_count(s) > RULES.threshold || side == s.blind) return;
    Raw r(s.p);
    uint64_t off = s.off_turns[side] ? s.off[side] : 0;
    uint64_t forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
    int fs = active_forced_raw(s, r, side, forbid);
    uint64_t steps = first_slide_targets(s, r, side, off, forbid);
    for (Hand hh = hand; hh; hh &= hh - 1) {
        int c = hctz(hh);
        if (c == JOKER_PAQUET || c == JOKER_MAIN) {
            Hand pool = (c == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~JOKERS & can;
            for (Hand pp = pool; pp; pp &= pp - 1) {
                int c2 = hctz(pp);
                if (card_legal(s, h, c2, r, side, opp, off, forbid, fs, steps, scratch))
                    keys.push_back(c * 256 + c2);
            }
        } else if (card_legal(s, h, c, r, side, opp, off, forbid, fs, steps, scratch)) {
            keys.push_back(c * 256);
        }
    }
}

// The counters in the random games of a search. A counter only serves just after the right card: when one
// can be played, is it better to play it or to keep it? For each side and each counter, the results of the
// games where it was played and of those where it was kept (one decision counts one game) say it.
struct CounterGames {
    struct Arm { double games = 0, points = 0; } arm[2][NB_CARDS][2];       // [side][counter][0 kept, 1 played]
    struct Decision { int side, card; bool played; };
    std::vector<Decision> now;                        // the decisions of the game being played

    // The chance to play it, from the gap between the two shares and its uncertainty: the more the games favour
    // playing, the nearer to 0.9. A rule to choose, not a true probability: the games of a search are not independent.
    // 1/2 without games; between 1/10 and 9/10, so that both are always tried.
    double chance(int side, int card) const {
        double q[2], var = 0;
        for (int k = 0; k < 2; k++) {
            const Arm& a = arm[side][card][k];
            q[k] = (a.points + 1) / (a.games + 2);    // a win and a loss added
            var += q[k] * (1 - q[k]) / (a.games + 3);
        }
        return std::clamp(0.5 * std::erfc((q[0] - q[1]) / std::sqrt(2 * var)), 0.1, 0.9);
    }
    bool play(int side, int card, std::mt19937_64& rng) {
        const bool yes = double(rng() >> 11) * 0x1p-53 < chance(side, card);
        now.push_back({side, card, yes});
        return yes;
    }
    void end(double black) {                          // the result of the game: 1, 0.5 or 0 for Black
        for (const Decision& d : now) {
            Arm& a = arm[d.side][d.card][d.played];
            a.games++;
            a.points += d.side == Yolah::BLACK ? black : 1 - black;
        }
        now.clear();
    }
};

// Reusable per-search scratch buffers: zero heap allocations during playouts and zero 32 KB memset.
struct WorkBuf {
    std::vector<Child> ch, ch2, scratch;
    std::vector<MAct> act_tmp;
    std::vector<int> ord_tmp;
    std::vector<std::pair<int8_t, int8_t>> mv;
    std::vector<float> w;
    Hist h;
    std::array<int, 4096> ab_cnt{};
    std::array<float, 4096> ab_val{};
    std::vector<int> ab_touched;
    bool learn = false;                               // the chances of the counters: learnt, or 1/2
    CounterGames counters;
    WorkBuf() {
        ch.reserve(256); ch2.reserve(64); scratch.reserve(64);
        act_tmp.reserve(256); ord_tmp.reserve(256);
        mv.reserve(96); w.reserve(256); h.reserve(220); ab_touched.reserve(128);
    }
};

// Cached actions for ONE (node, card_key) or ONE lazy effect, sorted and deduplicated.
struct GEntry {
    std::vector<Child> ch;
    std::vector<MAct> acts;
    std::vector<float> prior;
    bool has_move_prior = false;
    int move_lv = 1;
};

void build_entry(const St& s, std::vector<Child>& ch, bool with_guide, bool from_lazy, WorkBuf& wb, GEntry& e) {
    e.ch.clear(); e.acts.clear(); e.prior.clear(); e.has_move_prior = false;
    if (ch.empty()) return;
    wb.act_tmp.resize(ch.size());
    wb.ord_tmp.resize(ch.size());
    for (size_t i = 0; i < ch.size(); i++) { wb.act_tmp[i] = act_of_gem(ch[i], s); wb.ord_tmp[i] = int(i); }
    std::sort(wb.ord_tmp.begin(), wb.ord_tmp.end(), [&](int x, int y) {
        return std::lexicographical_compare(wb.act_tmp[x].v, wb.act_tmp[x].v + MLEVELS,
                                            wb.act_tmp[y].v, wb.act_tmp[y].v + MLEVELS);
    });
    e.ch.reserve(ch.size());
    e.acts.reserve(ch.size());
    for (int i : wb.ord_tmp) {
        if (!e.acts.empty() && std::equal(wb.act_tmp[i].v, wb.act_tmp[i].v + MLEVELS, e.acts.back().v)) continue;
        e.ch.push_back(ch[i]);
        e.acts.push_back(wb.act_tmp[i]);
    }
    if (!with_guide || e.ch.empty()) return;
    const Child& first = e.ch[0];
    int side = s.p.current_player();
    int id = first.copy ? first.copy : first.card;
    if (first.lazy || first.failed || first.a < 0 || first.b < 0) return;
    if (s.swap_vs == side || !uses_own_move_guide(id)) return;
    Raw board = from_lazy ? raw_before_slide(first, side) : Raw(s.p);
    FastGuide fg(board, side);
    size_t n = e.ch.size();
    e.prior.resize(n);
    wb.ab_touched.clear();
    float top = -1e30f;
    for (size_t i = 0; i < n; i++) {
        int ab = e.ch[i].a * 64 + e.ch[i].b;
        if (wb.ab_cnt[ab]++ == 0) {
            wb.ab_touched.push_back(ab);
            float z = fg.score(e.ch[i].a, e.ch[i].b);
            wb.ab_val[ab] = z;
            if (z > top) top = z;
        }
    }
    float sum = 0;
    for (int ab : wb.ab_touched) {
        float p = fast_expf(wb.ab_val[ab] - top);
        sum += p;
        wb.ab_val[ab] = p / float(wb.ab_cnt[ab]);
    }
    if (sum > 0) {
        float inv = 1.0f / sum;
        for (size_t i = 0; i < n; i++) e.prior[i] = wb.ab_val[e.ch[i].a * 64 + e.ch[i].b] * inv;
        e.has_move_prior = true;
        e.move_lv = (!from_lazy && slide_first_card(id)) ? 1 : 3;
    }
    for (int ab : wb.ab_touched) wb.ab_cnt[ab] = 0;
}

// p: the squares chosen, for a card by_squares.
void gen_card_entry(const St& s, const Hist& h, int key0, const Picks& p, bool with_guide, WorkBuf& wb, GEntry& e) {
    wb.ch.clear();
    bool effect = false;   // the slides on a board already changed
    if (key0 == 0) {
        children(s, h, false, wb.ch);
    } else {
        const int card = key0 / 256, copy = key0 & 255, id = copy ? copy : card;
        effect = is_abnegation(id);
        Gen g(s, h, wb.ch);
        g.only_copy = copy;
        g.picks = &p;
        G_LAZY = !effect;
        g.card(uint8_t(card));
        G_LAZY = false;
    }
    build_entry(s, wb.ch, with_guide, effect, wb, e);
}

void gen_lazy_entry(const St& s, const Hist& h, const Child& lz, bool with_guide, WorkBuf& wb, GEntry& e) {
    wb.ch.clear();
    Gen g(s, h, wb.ch);
    g.only_copy = lz.copy;
    G_FX = lz.x; G_FY = lz.y;
    g.card(lz.card);
    G_FX = G_FY = -99;
    std::erase_if(wb.ch, [&](const Child& c) { return c.copy != lz.copy || c.x != lz.x || c.y != lz.y; });
    build_entry(s, wb.ch, with_guide, true, wb, e);
}

inline size_t draw_softmax(std::vector<float>& w, size_t n, std::mt19937_64& rng) {
    float top = w[0];
    for (size_t i = 1; i < n; i++) if (w[i] > top) top = w[i];
    float sum = 0;
    for (size_t i = 0; i < n; i++) sum += (w[i] = fast_expf(w[i] - top));
    float x = float(rng() >> 40) * 0x1p-24f * sum;
    for (size_t i = 0; i + 1 < n; i++) if ((x -= w[i]) < 0) return i;
    return n - 1;
}

// Draw a child from `ch` (non-empty) using GUIDE on its own-piece (a, b) slide/move when applicable,
// dividing by multiplicity of (a, b) so every distinct slide keeps its exact GUIDE probability.
size_t pick_card_child(const St& s, const std::vector<Child>& ch, bool from_lazy, float guide,
                       WorkBuf& wb, std::mt19937_64& rng) {
    size_t n = ch.size();
    if (n == 1) return 0;
    const Child& first = ch[0];
    int id = first.copy ? first.copy : first.card;
    if (guide <= 0 || first.failed || first.a < 0 || first.b < 0 || !uses_own_move_guide(id))
        return size_t(rng() % n);
    int side = s.p.current_player();
    Raw board = from_lazy ? raw_before_slide(first, side) : Raw(s.p);
    FastGuide fg(board, side);
    wb.ab_touched.clear();
    for (size_t i = 0; i < n; i++) {
        int ab = ch[i].a * 64 + ch[i].b;
        if (wb.ab_cnt[ab]++ == 0) {
            wb.ab_touched.push_back(ab);
            wb.ab_val[ab] = guide * fg.score(ch[i].a, ch[i].b);
        }
    }
    size_t nu = wb.ab_touched.size();
    wb.w.resize(nu);
    for (size_t u = 0; u < nu; u++) wb.w[u] = wb.ab_val[wb.ab_touched[u]];
    int target_ab = wb.ab_touched[draw_softmax(wb.w, nu, rng)];
    int k = int(rng() % wb.ab_cnt[target_ab]);
    for (int ab : wb.ab_touched) wb.ab_cnt[ab] = 0;
    for (size_t i = 0; i < n; i++)
        if (ch[i].a * 64 + ch[i].b == target_ab && k-- == 0) return i;
    return 0;
}

// wait (mctsgemini2): a side under an Embargo keeps its cards while the Embargo ends before the game.
double playout_gem(St s, WorkBuf& wb, bool with_cards, float guide, std::mt19937_64& rng, bool wait = false) {
    static const Hist none;
    auto draw = [&](size_t n) { return size_t(rng() % n); };
    for (int k = 0; !terminal(s) && k < 200; k++) {
        int side = s.p.current_player(), opp = 1 - side;
        bool has_any_card = with_cards && (s.hand[0] | s.hand[1]);
        const Hand can = allowed(s, side), my_hand = s.hand[side] & (can | JOKERS);
        bool may = with_cards && my_hand && !(s.frozen & (1 << side))
                && s.swap_vs != side && side != s.blind && free_count(s) <= RULES.threshold;
        int pick = 0;
        bool done = false;
        if (may) {
            // the moves the side still has, about: the last squares are rarely all played
            int rem = std::max(1, (free_count(s) - 8) / 2);
            // a card played under an Embargo costs 2 points or a turn: only Libération, which lifts it
            bool hold = wait && s.emb_turns[side] && rem > int(s.emb_turns[side]);
            int ctrs[NB_CARDS], nc = 0;
            int norms[NB_CARDS], nn = 0;
            bool check_ctrs = (my_hand & COUNTERS) != 0;
            Raw r(s.p);
            uint64_t off = 0, forbid = 0, steps = 0;
            int fs = -1;
            if (check_ctrs) {
                off = s.off_turns[side] ? s.off[side] : 0;
                forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
                fs = active_forced_raw(s, r, side, forbid);
                steps = first_slide_targets(s, r, side, off, forbid);
            }
            for (Hand hh = my_hand; hh; hh &= hh - 1) {
                int c = hctz(hh);
                if (is_blindage(c) || permanent_objective(c) || (hold && c != LIBERATION)) continue;
                if (is_counter(c)) {
                    // LIBERATION and SABOTAGE do NOT require s.lastcard[opp]
                    bool trig = (c == LIBERATION || c == SABOTAGE) ? true : (s.lastcard[opp] != 0);
                    if (trig && card_legal(s, wb.h, c, r, side, opp, off, forbid, fs, steps, wb.scratch))
                        ctrs[nc++] = c;
                } else {
                    if (c == JOKER_PAQUET && !(s.played[opp] & ~JOKERS & can)) continue;
                    if (c == JOKER_MAIN && !(s.hand[opp] & ~JOKERS & can)) continue;
                    norms[nn++] = c;
                }
            }
            if (nc && wb.learn) {
                // in a random order, until one is played: a good counter is not held back by the others
                while (nc && !pick) {
                    const size_t i = draw(size_t(nc));
                    if (wb.counters.play(side, ctrs[i], rng)) pick = ctrs[i];
                    ctrs[i] = ctrs[--nc];
                }
            } else if (nc && (rng() & 1)) {
                pick = ctrs[draw(size_t(nc))];
            }
            if (!pick && nn) {
                // every card played is followed by a turn without one: nn cards take nn − 1 moves more
                int slots = wait ? std::max(1, rem - (nn - 1)) : rem;
                if (draw(size_t(slots + 1)) < size_t(nn)) pick = norms[draw(size_t(nn))];
            }
        }
        int copy = 0;
        if (pick == JOKER_PAQUET || pick == JOKER_MAIN) {   // the card copied first, each as likely
            Raw r(s.p);
            const uint64_t off = s.off_turns[side] ? s.off[side] : 0;
            const uint64_t forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
            const int fs = active_forced_raw(s, r, side, forbid);
            const uint64_t steps = first_slide_targets(s, r, side, off, forbid);
            int copies[NB_CARDS], nk = 0;
            for (Hand pp = (pick == JOKER_PAQUET ? s.played[opp] : s.hand[opp]) & ~JOKERS & can; pp; pp &= pp - 1)
                if (card_legal(s, wb.h, hctz(pp), r, side, opp, off, forbid, fs, steps, wb.scratch)) copies[nk++] = hctz(pp);
            if (nk) copy = copies[draw(size_t(nk))];
            else pick = 0;
        }
        if (pick) {
            const int id = copy ? copy : pick;
            Picks squares;
            wb.ch.clear();
            { Gen g(s, wb.h, wb.ch);
              g.only_copy = copy;
              // Abnégation: the piece and the number of squares at random, the squares by our moves (as
              // with random ones, the card would lose the game: the search would get rid of it early)
              const bool drawn = by_squares(id) && !is_abnegation(id);
              if (drawn) g.picks = &squares;
              if (!drawn || g.random_picks(id, rng, squares)) {
                  G_LAZY = true;
                  g.card(uint8_t(pick));
                  G_LAZY = false;
              } }
            if (!wb.ch.empty()) {
                Child chosen;
                if (wb.ch[0].lazy) {
                    Child lz = wb.ch[draw(wb.ch.size())];
                    wb.ch2.clear();
                    { Gen g(s, wb.h, wb.ch2); g.only_copy = copy; G_FX = lz.x; G_FY = lz.y; g.card(lz.card); G_FX = G_FY = -99; }
                    std::erase_if(wb.ch2, [&](const Child& x) { return x.copy != lz.copy || x.x != lz.x || x.y != lz.y; });
                    if (!wb.ch2.empty()) {
                        chosen = wb.ch2[pick_card_child(s, wb.ch2, true, guide, wb, rng)];
                        done = true;
                    }
                } else {
                    chosen = wb.ch[pick_card_child(s, wb.ch, false, guide, wb, rng)];
                    if (squares.n) set_squares(chosen.s, side, id, squares);
                    done = true;
                }
                if (done) {
                    CARDS_SEEN[pick]++;
                    if (has_any_card && !chosen.failed) wb.h.push_back(s);
                    s = chosen.s;
                    continue;
                }
            }
        }
        // Ordinary slide (fast path via magic bitboards + in-place update when unrestricted)
        Raw r(s.p);
        wb.mv.clear();
        if (!(s.frozen & (1 << side)) && s.swap_vs != side) {
            uint64_t off = s.off_turns[side] ? s.off[side] : 0;
            uint64_t forbid = (s.shield_vs == side ? s.shield : 0) | (s.zone_turns[side] ? s.zone[side] : 0) | off;
            if (!s.restr_turns[side] && !forbid && s.forced_vs != side) {
                uint64_t occ = r.occ(), fr = ~occ;
                for (uint64_t bb = r.pc[side]; bb; bb &= bb - 1) {
                    int a = std::countr_zero(bb);
                    for (uint64_t t = attacks_bb(Square(a), occ) & fr; t; t &= t - 1)
                        wb.mv.push_back({int8_t(a), int8_t(std::countr_zero(t))});
                }
            } else {
                Gen g(s, none, wb.ch);
                g.slides(r, [&](int a, int b, int) { wb.mv.push_back({int8_t(a), int8_t(b)}); });
            }
        }
        if (wb.mv.empty()) {
            children(s, none, false, wb.ch);
            Child chosen = wb.ch[draw(wb.ch.size())];
            if (has_any_card) wb.h.push_back(s);
            s = chosen.s;
        } else {
            size_t at = 0;
            if (guide > 0 && wb.mv.size() > 1) {
                FastGuide fg(r, side);
                wb.w.resize(wb.mv.size());
                for (size_t i = 0; i < wb.mv.size(); i++)
                    wb.w[i] = guide * fg.score(wb.mv[i].first, wb.mv[i].second);
                at = draw_softmax(wb.w, wb.mv.size(), rng);
            } else {
                at = draw(wb.mv.size());
            }
            if (has_any_card) wb.h.push_back(s);
            apply_plain_slide(s, side, wb.mv[at].first, wb.mv[at].second);
        }
    }
    const double black = result_black(s);
    if (wb.learn) wb.counters.end(black);
    return black;
}

// Flat pool tree node: 32 bytes, zero per-node heap allocations.
struct GNode {
    int v = 0;
    int n = 0;
    int first_child = -1;
    int next_sib = -1;
    double w = 0;
    uint8_t side = 0;
    uint8_t ply_end = 0;   // 1 on the last decision node of a ply (stops root extraction before ply 1)
};

inline int find_child(const std::vector<GNode>& T, int parent, int v) {
    for (int x = T[parent].first_child; x >= 0; x = T[x].next_sib) {
        if (T[x].v == v) return x;
        if (T[x].v > v) break;
    }
    return -1;
}

inline int insert_child(std::vector<GNode>& T, int parent, int v, int side) {
    int nxt = int(T.size());
    T.push_back(GNode{v, 0, -1, -1, 0.0, uint8_t(side), 0});
    int prev = -1, cur = T[parent].first_child;
    while (cur >= 0 && T[cur].v < v) { prev = cur; cur = T[cur].next_sib; }
    T[nxt].next_sib = cur;
    if (prev < 0) T[parent].first_child = nxt;
    else T[prev].next_sib = nxt;
    return nxt;
}

struct GKeyHash {
    size_t operator()(const std::tuple<int, int, Hand, Hand>& k) const {
        auto [n, c, a, b] = k;
        uint64_t h = uint64_t(n) * 0x9E3779B97F4A7C15ULL ^ uint64_t(c) * 0xBF58476D1CE4E5B9ULL;
        h ^= uint64_t(a) * 31ULL ^ uint64_t(a >> 64) * 131ULL ^ uint64_t(b) * 7919ULL ^ uint64_t(b >> 64);
        return std::hash<uint64_t>()(h);
    }
};

}  // namespace mcts_gem

Child mcts_gemini(const St& real, const St& pub, const Hist& game, std::mt19937_64& rng, long& nodes) {
    using namespace mcts_gem;
    int side = real.p.current_player(), opp = 1 - side;
    std::vector<Child> root_ch;
    // Two ordinary actions already rule out a forced move. Generating every
    // effect times every slide here can dwarf a shallow search.
    children(pub, game, false, root_ch);
    const bool deferred = root_ch.size() > 1;
    if (!deferred) children(pub, game, true, root_ch);
    if (root_ch.size() == 1) return root_ch[0];

    std::vector<int> pool;
    for (Hand h = RULES.prior & ~real.played[opp]; h; h &= h - 1) pool.push_back(hctz(h));
    int m_opp = std::min<int>(hpop(real.hand[opp]), int(pool.size()));

    std::vector<GNode> T;
    T.reserve(8192);
    T.push_back(GNode{});

    // Per-(node, card_key, hands) cache of generated actions (lazy per card).
    std::unordered_map<std::tuple<int, int, Hand, Hand>, int, GKeyHash> cache_of;
    std::vector<GEntry> cache;
    size_t kept = 0, budget = size_t(RULES.mcts_mem) * 1000000 / sizeof(Child);
    GEntry tmp, tmp2;

    std::vector<int> path, keys, known_idx;
    path.reserve(256); keys.reserve(64); known_idx.reserve(64);
    std::vector<std::array<int, 3>> vals;
    vals.reserve(64);
    std::vector<float> pr;
    pr.reserve(64);
    static thread_local WorkBuf wb;
    wb.learn = ME && ME->ctr;
    wb.counters = {};

    // Only the last 4 states of `game` are ever read by any card (MACHINE4 needs 4).
    const size_t keep_hist = std::min(game.size(), size_t(4));
    const size_t hist_off = game.size() - keep_hist;

    const int its = !ME ? RULES.mcts : ME->it ? ME->it : INT_MAX;
    const bool with_cards = !ME || ME->cards != 0;
    const float guide = ME ? float(ME->g) : 1.0f;
    const bool corrected = ME && ME->gemini == 2;
    const float share = ME ? float(ME->share) : 0.5f;
    const double puct = ME ? ME->puct : 0.7;
    const double explore = ME ? ME->c : RULES.mcts_c;
    const bool timed = ME && ME->ms > 0;
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(timed ? ME->ms : 1 << 30);

    // One of m values (increasing) at node `at`, without a prior: Progressive Widening + UCB1. Avoids
    // PUCT's 1/m exploration collapse on high-branching cards (METEORES, PONT...).
    std::vector<int> opts;
    auto choose_uniform = [&](size_t m, auto value, int at, bool fresh_node) -> int {
        if (m == 1) return 0;
        if (fresh_node) return int(rng() % m);
        const GNode& me = T[at];
        int target = std::min<int>(int(m), std::max(2, int(std::ceil(2.0 * std::sqrt(double(me.n + 1))))));
        int nknown = 0, nfresh = 0, fresh_q = -1;
        known_idx.clear();
        int x = me.first_child;
        for (size_t q = 0; q < m; q++) {
            int v = value(q);
            while (x >= 0 && T[x].v < v) x = T[x].next_sib;
            if (x >= 0 && T[x].v == v) {
                nknown++;
                known_idx.push_back(int(q));
                known_idx.push_back(x);
            } else if (++nfresh == 1 || rng() % nfresh == 0) {
                fresh_q = int(q);
            }
        }
        if (nknown < target && fresh_q >= 0) return fresh_q;
        double lnN = std::log(double(std::max(2, me.n)));
        double best = -1e18;
        int ties = 0, chosen = 0;
        for (size_t idx = 0; idx < known_idx.size(); idx += 2) {
            const GNode& kn = T[known_idx[idx + 1]];
            double u = kn.w / kn.n + explore * std::sqrt(lnN / kn.n);
            if (u > best + 1e-12) { best = u; ties = 1; chosen = known_idx[idx]; }
            else if (u >= best - 1e-12 && rng() % ++ties == 0) chosen = known_idx[idx];
        }
        return chosen;
    };

    std::vector<int> forced;   // the first choices of the root's turn, once they are made
    auto run = [&](int n) { for (int it = 0; it < n; it++) {
        if (timed && (it & 31) == 31 && std::chrono::steady_clock::now() >= end) break;
        St s = real;
        s.blind = 2;
        if (RULES.hidden) {
            Hand dh = 0;
            std::vector<int> p = pool;
            for (int i = 0; i < m_opp; i++) {
                size_t j = i + rng() % (p.size() - i);
                std::swap(p[i], p[j]);
                dh |= hbit(p[i]);
            }
            s.hand[opp] = dh;
            s.obj[opp] &= uint8_t(~s.perm[opp]);
            s.perm[opp] = 0;
        }
        wb.h.assign(game.begin() + long(hist_off), game.end());
        path.assign(1, 0);
        int cur = 0;
        bool expanded = false;

        while (!terminal(s) && !expanded) {
            int to_side = s.p.current_player();
            const bool decided = cur == 0 && !forced.empty();
            // ── Level 0: choose NONE or a legal card (without generating any card's actions!) ──
            legal_card_keys(s, wb.h, keys, wb.scratch);
            size_t m0 = keys.size();
            int chosen0 = 0;
            if (decided) chosen0 = int(std::find(keys.begin(), keys.end(), forced[0]) - keys.begin());
            else if (m0 > 1) {
                // The cards' part of the prior, shared equally by the playable cards (a Joker's part:
                // by the cards it can copy); the rest for none. With `share` = 1/2 (mctsgemini), half.
                // Below (mctsgemini2), the number of cards over the moves left, between `share` and
                // 1/2: early in the game the search goes to the slides, and the cards wait.
                int copies[NB_CARDS] = {}, n_cards = 0;
                for (size_t q = 1; q < m0; q++) n_cards += !copies[keys[q] / 256]++;
                pr.resize(m0);
                float moves = float(std::max(1, (free_count(s) - 8) / 2));
                float of_cards = std::clamp(float(n_cards) / (moves + 1), share, 0.5f);
                pr[0] = 1 - of_cards;
                for (size_t q = 1; q < m0; q++) pr[q] = of_cards / float(n_cards * copies[keys[q] / 256]);
                const GNode& me = T[cur];
                double mean = 0.5;
                if (cur == 0) {
                    double sw = 0; int sn = 0;
                    for (int x = me.first_child; x >= 0; x = T[x].next_sib) { sw += T[x].w; sn += T[x].n; }
                    if (sn) mean = sw / sn;
                } else if (me.n) {
                    mean = me.side != to_side ? 1.0 - me.w / me.n : me.w / me.n;
                }
                double rootN = std::sqrt(double(me.n) + 1.0);
                double best = -1e18;
                int ties = 0, x = me.first_child;
                for (size_t q = 0; q < m0; q++) {
                    int v = keys[q];
                    while (x >= 0 && T[x].v < v) x = T[x].next_sib;
                    bool known = x >= 0 && T[x].v == v;
                    double n = known ? double(T[x].n) : 0.0;
                    double u = (known ? T[x].w / n : mean) + puct * pr[q] * rootN / (1.0 + n);
                    if (u > best + 1e-12) { best = u; ties = 1; chosen0 = int(q); }
                    else if (u >= best - 1e-12 && rng() % ++ties == 0) chosen0 = int(q);
                }
            }
            int key0 = keys[chosen0];
            int nxt0 = find_child(T, cur, key0);
            if (nxt0 < 0) { nxt0 = insert_child(T, cur, key0, to_side); expanded = true; }
            int state_node = cur;
            cur = nxt0;
            path.push_back(cur);

            // ── The squares of a card by_squares, one after the other ──
            const int id = key0 & 255 ? key0 & 255 : key0 / 256;
            Picks squares;
            if (by_squares(id)) {
                const Gen g(s, wb.h, wb.scratch);
                for (g.options(id, squares, opts); !opts.empty(); g.options(id, squares, opts)) {
                    const size_t made = size_t(squares.n) + 1;
                    const int v = decided && made < forced.size() ? forced[made] : opts[choose_uniform(opts.size(), [&](size_t q) { return opts[q]; }, cur, expanded)];
                    int nxt = find_child(T, cur, v);
                    if (nxt < 0) { nxt = insert_child(T, cur, v, to_side); expanded = true; }
                    cur = nxt;
                    path.push_back(cur);
                    squares.add(v);
                }
            }

            // ── Generate ONLY the selected card's actions, cached per (state_node, key0, hands): the
            // slides of Cibles and of a Zone interdite are the same for all squares, not Abnégation's ──
            const GEntry* e;
            auto ckey = is_abnegation(id) ? std::make_tuple(cur, -1, s.hand[0], s.hand[1])
                                          : std::make_tuple(state_node, key0, s.hand[0], s.hand[1]);
            if (auto f = cache_of.find(ckey); f != cache_of.end()) {
                e = &cache[f->second];
            } else {
                gen_card_entry(s, wb.h, key0, squares, guide > 0, wb, tmp);
                if (T[cur].n >= 1 && kept + tmp.ch.size() <= budget) {
                    kept += tmp.ch.size();
                    cache_of[ckey] = int(cache.size());
                    cache.push_back(std::move(tmp));
                    tmp = GEntry{};
                    e = &cache.back();
                } else {
                    e = &tmp;
                }
            }
            if (e->ch.empty()) break;

            // ── Levels 1..4: effect and/or slide decisions ──
            int lo = 0, hi = int(e->acts.size());
            for (int lv = 1; lv < MLEVELS; lv++) {
                if (hi - lo == 1 && e->ch[lo].lazy) {
                    auto k2 = std::make_tuple(cur, -1, s.hand[0], s.hand[1]);
                    if (auto f = cache_of.find(k2); f != cache_of.end()) {
                        e = &cache[f->second];
                    } else {
                        GEntry& t2 = (e == &tmp) ? tmp2 : tmp;
                        gen_lazy_entry(s, wb.h, e->ch[lo], guide > 0, wb, t2);
                        if (kept + t2.ch.size() <= budget) {
                            kept += t2.ch.size();
                            cache_of[k2] = int(cache.size());
                            cache.push_back(std::move(t2));
                            t2 = GEntry{};
                            e = &cache.back();
                        } else {
                            e = &t2;
                        }
                    }
                    lo = 0; hi = int(e->acts.size());
                    if (!hi) break;
                }
                auto value = [&](int i) { return e->acts[size_t(i)].v[lv]; };
                if (value(lo)==-1 && value(hi-1)==-1) continue;

                vals.clear();
                for (int i = lo; i < hi;) {
                    int v = value(i);
                    int j = i + 1;
                    while (j < hi && value(j) == v) j++;
                    vals.push_back({v, i, j});
                    i = j;
                }
                size_t m = vals.size();
                int chosen = 0;
                if (m > 1) {
                    bool use_prior = e->has_move_prior && (lv == e->move_lv || lv == e->move_lv + 1);
                    if (use_prior) {
                        pr.resize(m);
                        float sum = 0;
                        for (size_t q = 0; q < m; q++) {
                            float sp = 0;
                            for (int i = vals[q][1]; i < vals[q][2]; i++) sp += e->prior[size_t(i)];
                            pr[q] = sp; sum += sp;
                        }
                        if (sum > 0) for (float& x : pr) x /= sum;
                        else pr.assign(m, 1.0f / float(m));

                        if (expanded) {
                            float x = float(rng() >> 40) * 0x1p-24f;
                            chosen = int(m) - 1;
                            for (size_t q = 0; q + 1 < m; q++) if ((x -= pr[q]) < 0) { chosen = int(q); break; }
                        } else {
                            const GNode& me = T[cur];
                            double mean = me.n ? (me.side != to_side ? 1.0 - me.w / me.n : me.w / me.n) : 0.5;
                            double rootN = std::sqrt(double(me.n) + 1.0);
                            double best = -1e18;
                            int ties = 0, x = me.first_child;
                            for (size_t q = 0; q < m; q++) {
                                int v = vals[q][0];
                                while (x >= 0 && T[x].v < v) x = T[x].next_sib;
                                bool known = x >= 0 && T[x].v == v;
                                double n = known ? double(T[x].n) : 0.0;
                                double u = (known ? T[x].w / n : mean) + puct * pr[q] * rootN / (1.0 + n);
                                if (u > best + 1e-12) { best = u; ties = 1; chosen = int(q); }
                                else if (u >= best - 1e-12 && rng() % ++ties == 0) chosen = int(q);
                            }
                        }
                    } else {
                        chosen = choose_uniform(m, [&](size_t q) { return vals[q][0]; }, cur, expanded);
                    }
                }
                int v = vals[chosen][0];
                int nxt = find_child(T, cur, v);
                if (nxt < 0) { nxt = insert_child(T, cur, v, to_side); expanded = true; }
                lo = vals[chosen][1]; hi = vals[chosen][2];
                cur = nxt;
                path.push_back(cur);
            }
            if (lo >= int(e->ch.size())) break;
            T[cur].ply_end = 1;
            if (!e->ch[lo].failed) wb.h.push_back(s);
            s = e->ch[lo].s;
            if (squares.n && !is_abnegation(id)) set_squares(s, to_side, id, squares);
        }

        double r = terminal(s) ? result_black(s) : playout_gem(s, wb, with_cards, guide, rng, corrected);
        for (size_t k = 1; k < path.size(); k++) {
            GNode& x = T[path[k]];
            x.n++;
            x.w += (x.side == Yolah::BLACK) ? r : (1.0 - r);
        }
        T[0].n++;
        nodes++;
    } };
    run(its);

    // Root move selection:
    // At lv = 0, use 1-sigma LCB among well-visited children (n >= max_n / 4) to neutralize
    // the 0.5 vs 0.5/(m-1) prior asymmetry on visit counts; below lv = 0, most visited (Q tie-break).
    auto pick_root_child = [&](int parent, bool use_lcb) {
        int max_n = 0;
        for (int x = T[parent].first_child; x >= 0; x = T[x].next_sib)
            if (T[x].n > max_n) max_n = T[x].n;
        int best = -1;
        double best_sc = -1e18;
        int min_n = (use_lcb && max_n >= 16) ? std::max(4, max_n / 4) : 1;
        for (int x = T[parent].first_child; x >= 0; x = T[x].next_sib) {
            if (T[x].n < min_n) continue;
            double sc = (use_lcb && max_n >= 16)
                      ? (T[x].w / T[x].n - 0.5 / std::sqrt(double(T[x].n)))
                      : (double(T[x].n) + 1e-6 * (T[x].w / std::max(1, T[x].n)));
            if (sc > best_sc) { best_sc = sc; best = x; }
        }
        return best;
    };

    int b0 = pick_root_child(0, !corrected);
    if (b0 < 0) return root_ch[0];
    int key0 = T[b0].v;
    if (const int id = key0 & 255 ? key0 & 255 : key0 / 256; by_squares(id)) {
        // Several choices for one turn: the squares, then the slide. The search goes on before each
        // of them, all from the choices made, up to a quarter of its iterations: the last choices
        // would otherwise rest on a few games.
        const int enough = T[0].n / 4;
        Picks squares;
        const Gen g(pub, game, wb.scratch);
        std::vector<int> next;
        int at = b0;
        auto decide = [&] {
            if (T[at].n < enough) run(enough - T[at].n);
            at = pick_root_child(at, false);
            return T[at].v;
        };
        forced.assign(1, key0);
        for (g.options(id, squares, next); !next.empty(); g.options(id, squares, next)) {
            const int v = decide();
            forced.push_back(v);
            squares.add(v);
        }
        const int a = decide(), b = T[pick_root_child(at, false)].v;
        gen_card_entry(pub, game, key0, squares, false, wb, tmp);
        for (Child c : tmp.ch)
            if (c.a == a && c.b == b) {
                c.x = squares.v[0]; c.y = squares.v[1];
                if (!is_abnegation(id)) set_squares(c.s, side, id, squares);
                return c;
            }
        fprintf(stderr, "mctsgemini: card %d, the action chosen is not found\n", id);
        std::abort();
    }
    std::vector<int> chosen_vals;
    chosen_vals.push_back(key0);
    int cur = b0;
    while (!T[cur].ply_end && T[cur].first_child >= 0) {
        int b = pick_root_child(cur, false);
        if (b < 0) break;
        chosen_vals.push_back(T[b].v);
        cur = b;
    }
    if (deferred && key0) {
        root_ch.clear();
        Gen g(pub,game,root_ch);
        g.card(uint8_t(key0 / 256));
        // Keep the original fallback order even for an inconsistent key.
        if (std::none_of(root_ch.begin(),root_ch.end(),[&](const Child& x) {
                return x.card * 256 + x.copy == key0;
            })) children(pub,game,true,root_ch);
    }
    for (const Child& c : root_ch) {
        MAct a = act_of_gem(c, pub);
        if (a.v[0] != key0) continue;
        if (chosen_vals.size() >= 2 && chosen_vals[1] == -2) return c;
        size_t pos = 1;
        bool ok = true;
        for (int lv = 1; lv < MLEVELS; lv++) {
            if (a.v[lv] == -1) continue;
            if (pos >= chosen_vals.size() || a.v[lv] != chosen_vals[pos]) { ok = false; break; }
            pos++;
        }
        if (ok && pos == chosen_vals.size()) return c;
    }
    for (const Child& c : root_ch) if (act_of_gem(c, pub).v[0] == key0) return c;
    return root_ch[0];
}
