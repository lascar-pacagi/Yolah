// The rules of the cards for doc/deck_cards.html, compiled to WebAssembly by doc/build_deck_cards.py.
//
// Nothing here decides what a card does: every action comes from doc/final_deck_cards.cpp, the
// commented copy of the rules, which test/final_deck_mcts_check.sh compares with the prototype.
// This file is included, not linked, because the page also needs Gen::reach (the squares that
// Targets and Forbidden zone may choose).
//
// One game at a time. The page asks for a list of actions, narrows it click after click, then
// plays one of them by its index.
#include "../../final_deck_cards.cpp"
#include <sstream>
using namespace final_deck;

static St s;                                  // the position
static Hist past;                             // the ones before it, for Machine and the counters
static std::vector<std::pair<St, Hist>> undo_stack;
static std::vector<Child> acts;               // the last list asked for
static std::string answer;                    // the last text returned to the page
static Picks picks;                           // the squares chosen for a card played square by square
static int picked_card = 0;

static uint64_t squares(const char* t) {      // "a1 c4" -> a bitboard
    uint64_t m = 0;
    for (; *t; t++) if (*t >= 'a' && *t <= 'h' && t[1] >= '1' && t[1] <= '8') m |= bit(sqr(*t - 'a', t[1] - '1'));
    return m;
}
static Hand hand_of(const char* t) {          // "7 11" -> a hand
    Hand h = 0; int c;
    for (std::istringstream in(t); in >> c;) h |= hbit(c);
    return h;
}
static std::string list(uint64_t m) {
    std::string r = "[";
    for (; m; m &= m - 1) r += (r.size() > 1 ? "," : "") + std::to_string(std::countr_zero(m));
    return r + "]";
}
static std::string cards(Hand h) {
    std::string r = "[";
    for (; h; h &= h - 1) r += (r.size() > 1 ? "," : "") + std::to_string(hctz(h));
    return r + "]";
}
static std::string board(const Raw& r) {
    return "\"pc\":[" + list(r.pc[0]) + "," + list(r.pc[1]) + "],\"holes\":" + list(r.hole);
}
static const char* say(std::string t) { answer = std::move(t); return answer.c_str(); }

// The actions of `acts`: [from, to, x, y, copied card, stopped by a Blindage, effect without its slides]
static const char* say_acts() {
    std::string r = "[";
    for (const Child& c : acts) {
        if (r.size() > 1) r += ",";
        r += "[" + std::to_string(c.a) + "," + std::to_string(c.b) + "," + std::to_string(c.x) + "," + std::to_string(c.y)
           + "," + std::to_string(c.copy) + "," + (c.failed ? "1" : "0") + "," + (c.lazy ? "1" : "0") + "]";
    }
    return say(r + "]");
}

extern "C" {

void setup(const char* black, const char* white, const char* holes, int side, const char* black_hand, const char* white_hand) {
    static const bool ready = [] { magic::init(); init(); return true; }();
    (void)ready;
    s = St(); past.clear(); undo_stack.clear(); acts.clear();
    s.p.set_state(squares(black), squares(white), squares(holes), 0, 0, uint16_t(side));
    deal(s, hand_of(black_hand), hand_of(white_hand));
}

const char* state() {
    const Raw r(s.p);
    std::ostringstream o;
    auto two = [&](const char* name, auto f) { o << ",\"" << name << "\":[" << f(0) << "," << f(1) << "]"; };
    o << "{" << board(r) << ",\"side\":" << int(s.p.current_player()) << ",\"free\":" << free_count(s);
    two("score", [&](int t) { return int(r.sc[t]); });
    two("hand", [&](int t) { return cards(s.hand[t]); });
    two("played", [&](int t) { return cards(s.played[t]); });
    two("rest", [&](int t) { return int(s.rest[t]); });
    two("frozen", [&](int t) { return s.frozen >> t & 1; });
    two("shield", [&](int t) { return list(s.shield_vs == t ? s.shield : 0); });       // against t, as the next ones
    two("forced", [&](int t) { return s.forced_vs == t ? int(s.forced_sq) : -1; });
    two("swap", [&](int t) { return s.swap_vs == t ? 1 + s.swap_owner : 0; });
    two("embargo", [&](int t) { return "[" + std::to_string(s.emb_turns[t]) + "," + std::to_string(s.emb_kind[t]) + "]"; });
    two("restr", [&](int t) { return "[" + std::to_string(s.restr_turns[t]) + "," + std::to_string(s.dirs[t]) + "," + std::to_string(s.maxlen[t]) + "]"; });
    two("zone", [&](int t) { return list(s.zone_turns[t] ? s.zone[t] : 0); });
    two("zoneTurns", [&](int t) { return int(s.zone_turns[t]); });
    two("off", [&](int t) { return list(s.off_turns[t] ? s.off[t] : 0); });
    two("offTurns", [&](int t) { return int(s.off_turns[t]); });
    two("obj", [&](int t) { return int(s.obj[t]); });                                  // for t, as the next ones
    two("done", [&](int t) { return int(s.obj_done[t]); });
    two("targets", [&](int t) { return list(s.targets[t]); });
    two("reached", [&](int t) { return list(s.reached[t]); });
    two("king", [&](int t) { return s.king_turns[t] || s.hunt_won == t ? int(s.king[t]) : -1; });
    two("kingTurns", [&](int t) { return int(s.king_turns[t]); });
    o << ",\"hunt\":" << int(s.hunt_won) << ",\"over\":" << (terminal(s) ? 1 : 0) << ",\"diff\":" << final_diff(s, 0)
      << ",\"last\":" << int(s.last_actor) << ",\"undo\":" << undo_stack.size() << "}";
    return say(o.str());
}

// The cards that can be played now: keys, card * 256 + copied card (0: without a card).
const char* playable() {
    std::vector<int> keys;
    legal_card_keys(s, past, keys);
    std::string r = "[";
    for (int k : keys) r += (r.size() > 1 ? "," : "") + std::to_string(k);
    return say(r + "]");
}

// The counters that the side to move could play here, if it held them all.
const char* answers() {
    St t = s;
    Hand h = 0;
    for (int c = 1; c < NB_CARDS; c++) if (is_counter(c)) h |= hbit(c);
    t.hand[t.p.current_player()] = h;
    t.hand[1 - t.p.current_player()] = 0;      // no Blindage
    std::string r = "[";
    for (; h; h &= h - 1) if (std::vector<Child> out; card_children(t, past, hctz(h), true, out), !out.empty()) r += (r.size() > 1 ? "," : "") + std::to_string(hctz(h));
    return say(r + "]");
}

const char* actions(int card, int copy) {
    picks = Picks(); picked_card = 0;
    if (!card) children(s, past, false, acts);
    else card_children(s, past, card, true, acts, copy);
    return say_acts();
}

// The slides after the effect i, and the board between the two.
const char* effect(int i) {
    const Child lz = acts[size_t(i)];
    std::vector<Child> out;
    effect_children(s, past, lz, out);
    acts = std::move(out);
    return say_acts();
}
const char* between() {
    const Child& c = acts.front();
    Raw r(c.s.p);
    if (c.a >= 0) { r.pc[s.p.current_player()] ^= bit(c.a) | bit(c.b); r.hole &= ~bit(c.a); }
    return say("{" + board(r) + "}");
}

// ── A card played square by square (Targets, Forbidden zone, Abnegation) ──
int by_square(int card) { return by_squares(card); }
int squares_needed(int card) { return is_abnegation(card) ? 0 : squares_of(card); }
// Targets and Forbidden zone: the squares to choose from, in any order.
const char* reachable(int card) {
    static const Hist none;
    std::vector<Child> unused;
    const Gen g(s, none, unused);
    return say(list(g.reach(card == CIBLES ? g.side : g.opp)));
}
void pick_start(int card) { picks = Picks(); picked_card = card; }
void pick(int sq) { picks.add(sq); }
const char* pick_next() {                      // Abnegation: what can come next, 64 to stop there
    std::vector<int> to;
    next_squares(s, picked_card, picks, to);
    std::string r = "[";
    for (int t : to) r += (r.size() > 1 ? "," : "") + std::to_string(t);
    return say(r + "]");
}
const char* pick_actions() { card_children(s, past, picked_card, false, acts, 0, &picks); return say_acts(); }

// Plays the action i of the last list.
void play(int i) {
    undo_stack.push_back({s, past});
    const int side = s.p.current_player();
    Child c = acts[size_t(i)];
    if (picked_card && !is_abnegation(picked_card)) set_squares(c.s, side, picked_card, picks);
    if (!c.failed) past.push_back(s);          // a counter stopped by a Blindage does not end the turn
    s = c.s;
    picked_card = 0;
}
void undo() {
    if (undo_stack.empty()) return;
    s = undo_stack.back().first; past = undo_stack.back().second;
    undo_stack.pop_back();
}

}
