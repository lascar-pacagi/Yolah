#include "micro_player.h"
#include "zobrist.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <vector>

MicroPlayer::MicroPlayer(uint64_t microseconds) : thinking_time(microseconds) {}

// --- Début de MicroPlayer::play(Yolah) : 50 lignes, max 80 car./ligne ---
Move MicroPlayer::play(Yolah y){static const char*W="=Bp9eKO6ED]G_bdYMWEUILU#1#"
"TV{;#RMcR#'XZORNGEIF%6}RCMNNWSQQOOVdOzPMRTISUMNJPPQORSNIQNJOUNOUQOHNMV1SQKNKPR"
"3^XX3,1H}NTRVTMV`OTS]Fpe#M1QXCOL7XLc=R%/}9GMTSNY|EPXTcp}=IBCIccKMUP/eC4F.JDU]R"
"SHHRHfGIqaZSeUJVQ#o#ILOZ#A`VKq#RVUVZL`so|aOcK75VOAPD]IKH(X}XV[MOKEBQKVO[wcPERO"
"KRQKSQLPKPSU;TLTCUS8$iLIx,;e}X[POVRUVIQ9WIfwyFLRTAP]THMA.3RiZQz}-88KGFaGM:=ikE"
"GSZQWE#^NJt#B#|A@YRV^`wHM4{7X}QGPPJMPSPMMPPRRJZQIXMOQSBLKDRQRWOSVWWRNNQQ1_URNP"
"DaKRNFVaRJUS9XTNUYSYSORSLSSMXKbKUXNNFKIKF$uTPI=Bc`LI+W[SPCV9c`^NQSBYIPISJoMEPT"
"NXNIRWJW^NXYRDPVVYOuGC}JJVO=YSD]oMMMMOKXGRR@KOKKFTOSLFOJONIWHSULLTIVRDRdMQNQWZ"
"GZYULTDWNRUaLSRDN_OONHUNGTRNNPHRKUSTO^IKVUHRPJ[GFWOUNGPSUTKNPMMQOLNMTMNNGINIYP"
"UZ]MSWXNZG`Y>PWT[QK";using namespace std;using U=uint64_t;using I=int16_t;using
M=uint16_t;using B=int8_t;using V=Move;using L=Yolah::MoveList;stop=0;L ml;y.
moves(ml);if(ml.size()<2){return ml[0];}struct TT{U k;I v;M m;B d,f;};static
auto w=[]{array<float,669>a;for(int i=669;i--;){int c=W[i];a[i]=(c-79-(c>63)-(c>
92))/(i<408?24.f:i<658?20.f:16.f);}return a;}();thread_local vector<TT>T(1<<20);
auto G=shift_all_directions;auto K=[](U x){return popcount(x);};auto D=[&](U a,U
b){return K(a)-K(b);};auto nw=chrono::steady_clock::now;auto fl=[&](U r,U f){for
(U q=0;r!=q;){q=r;r|=G(r)&f;}return r&f;};auto sm=[&](auto&&s,U p,U f,int&l)->
int{int b=0;for(U x=p;f&&l>0&&x;x&=x-1){auto q=lsb(x);for(U a=attacks_bb(q,~f)&f
;a&&--l>0;a&=a-1){auto t=lsb(a);b=max(b,1+s(s,p^1ULL<<q^1ULL<<t,f^1ULL<<t,l));if
(b==K(f)){return b;}}}return b;};auto ev=[&](){int c=y.nb_plies()&1,df=y.score(c
),m[2]{},lu=0,tr=0,i,j;U u=y.bitboard(c),t=y.bitboard(1-c),e=y.empty_bitboard(),
o=u|t|e,fr=~o,ru=fl(u,fr),rt=fl(t,fr),sh=ru&rt,su=ru&~rt,st=rt&~ru,q[2]{};if(!sh
&&K(su)<13&&K(st)<13){int a=192,b=192,d=df+sm(sm,u&G(su),su,a)-sm(sm,t&G(st),st,
b);if(a>0&&b>0){return I(d?(d>0?24500:-24500)+d:0);}}U iu=u,it=t,fu=u,ft=t,ne=0;
while(fu|ft){U s=iu|it|ne,nu=G(fu)&fr&~s,nt=G(ft)&fr&~s,b=nu&nt;ne|=(G(ne)&fr&~s
)|b;iu|=fu=nu&~b;it|=ft=nt&~b;}for(int k=2;k--;){for(U x=k?t:u;x;x&=x-1){U a=
attacks_bb(lsb(x),o)&fr;q[k]|=a;m[k]+=K(a);int l=K(G(x&-x)&fr),g=k?-1:1;lu+=g*l;
tr+=g*(l<2);}}float p=K(e)/56.f,id=D(iu&fr,it&fr),ad=D(su,st),h[24],z=w[668],f[
16]={df/8.f,p,float(!m[0]-!m[1]),(m[0]-m[1])/24.f,(m[0]+m[1])/48.f,D(q[0]&~q[1],
q[1]&~q[0])/20.f,D(q[0],q[1])/24.f,id/24.f,ad/24.f,D(iu&sh,it&sh)/20.f,lu/12.f,
tr/4.f,D(u&G(sh),t&G(sh))/4.f,ad*p/20.f,id*p/20.f,df*p/8.f};for(j=24;j--;){float
a=w[384+j];for(i=16;i--;){a+=w[j*16+i]*f[i];}h[j]=clamp(a,0.f,1.f);}for(j=10;j--
;){float a=w[648+j];for(i=24;i--;){a+=w[408+j*24+i]*h[i];}z+=w[658+j]*clamp(a,
0.f,1.f);}return I(tanh(z)*1e4);};auto DL=nw()+chrono::microseconds(
thinking_time);bool ST=0;U nd=0;M kl[128]{};int hi[4096]{};auto ab=[&](auto&&s,
int d,I a,I b,int p,U h)->I{if(!(++nd&2047)&&(stop||nw()>=DL)){ST=1;}if(ST){
return 0;}if(y.game_over()){I f=y.score(y.nb_plies()&1);return f?(f>0?25000:-
25000)+f:0;}I a0=a;auto&e=T[h&0xfffff];M tm=0;if(e.k==h){tm=e.m;if(e.d>=d&&(e.f
==1||(e.f==2?a=max(a,e.v):b=min(b,e.v),a>=b))){return e.v;}}if(!d){I v=ev();
return e={h,v,0,0,1},v;}L m0;y.moves(m0);int n=m0.size(),sc[100],c=y.nb_plies()&
1;for(int i=n;i--;){M r=m0[i].raw();sc[i]=r==tm?1<<28:r==kl[p]?1<<27:hi[r];}I bs
=-31000;V bm=m0[0];for(int i=0;i<n;i++){for(int j=i+1;j<n;j++){if(sc[j]>sc[i]){
swap(m0[i],m0[j]);swap(sc[i],sc[j]);}}V m=m0[i];U nh=zobrist::update(h,c,m);y.
play(m);auto go=[&](int D,I A,I B){return-s(s,D,A,B,p+1,nh);};int r=i?(d>2&&i>2)
+(d>4&&i>9):0;I v=go(d-1-r,i?-a-1:-b,-a);if(i&&v>a&&(r?(v=go(d-1,-a-1,-a))>a:1)
&&v<b){v=go(d-1,-b,-a);}y.undo(m);if(ST){return 0;}if(v>bs&&(bs=v,bm=m,v>a)&&(a=
v)>=b){M r=m.raw();kl[p]=r;hi[r]+=d*d;break;}}return e={h,bs,bm.raw(),B(d),B(bs
<=a0?3:bs>=b?2:1)},bs;};V bm=ml[0];U h0=zobrist::hash(y);for(int d=1;d<57;d++){I
v=ab(ab,d,-30000,30000,0,h0);if(ST){break;}auto&e=T[h0&0xfffff];if(e.k==h0&&e.m)
{bm=V(e.m);}if(abs(v)>24000){break;}}return bm;}
// --- Fin de MicroPlayer::play(Yolah) ---

std::string MicroPlayer::info() {
    return "micro player (50-line play(Yolah))";
}

json MicroPlayer::config() {
    json j;
    j["name"] = "MicroPlayer";
    j["microseconds"] = thinking_time;
    return j;
}

/*
===============================================================================
  VERSION LISIBLE (NON COMPACTE) DE MicroPlayer::play(Yolah y)
  -----------------------------------------------------------------------------
  Idée générale :
  Un moteur alpha-bêta complet et autonome qui tient intégralement dans une
  fonction de 50 lignes x 80 colonnes max :
    1. Poids embarqués (669 poids sur 9 lignes de texte ASCII 90 symboles) :
       Un petit MLP à 2 couches cachées (16 -> 24 -> 10 -> 1, activations
       Clipped-ReLU [0, 1] + tanh en sortie), distillé par Quantization-Aware
       Training (QAT) sur ~332 000 positions évaluées par NNUE_Persp.
       Codec 1 poids / caractère : codes ASCII 35..126 sans '?' (63) ni '\' (92),
       encodant un entier dans [-44, +45], divisé par l'échelle de la couche
       (24 pour L1, 20 pour L2, 16 pour L3).
    2. Solveur exact de régions isolées en fin de partie (sm) :
       Lorsque les composantes atteignables par les deux joueurs sont disjointes
       (ru & rt == 0) et petites (<= 12 cases chacune), une DFS bitboard bornée
       calcule le nombre exact maximal de coups restants pour chaque camp et
       renvoie le résultat exact de la partie (+/-24500 + diff, ou 0).
    3. 16 features bitboard topologiques rapides :
       - Différence de score, phase (trous / 56), passe forcée (!m0 - !m1)
       - Mobilité de dame (différence et somme via attacks_bb / magic bitboards)
       - Contrôle exclusif et total à 1 coup de dame (q0 & ~q1, q0 vs q1)
       - Voronoï simultané en 8-connexité (iu vs it) : total et zone disputée
       - Territoire solo (su = ru & ~rt vs st = rt & ~ru)
       - Somme des libertés adjacentes et pièces quasi-piégées (<= 1 liberté)
       - Nombre de pièces actives au contact de la zone disputée (sh)
       - 3 termes d'interaction avec la phase (solo*ph, voronoi*ph, score*ph)
    4. Recherche PVS + LMR + TT + Killer + History + Iterative Deepening :
       - Table de transposition thread_local (2^20 entrées = 16 Mo) persistante
         entre les coups et sûre pour les tournois en parallèle.
       - Tri des coups : coup TT > killer de la profondeur > table d'historique
         indexée directement par Move::raw() (0..4095).
       - Principal Variation Search (fenêtre nulle sur les coups i > 0) avec
         Late Move Reductions (r = (d>2 && i>2) + (d>4 && i>9)) et re-recherche
         si amélioration.
       - Approfondissement itératif d = 1..56 avec arrêt propre sur deadline
         (thinking_time en microsecondes) ou request_stop().
===============================================================================

Move MicroPlayer::play(Yolah y) {
    // 1) Chargement unique (thread-safe) des 669 poids du MLP 16 -> 24 -> 10 -> 1
    static const char* W = "... (669 caractères encodés sur 9 lignes) ...";
    static auto weights = []() {
        std::array<float, 669> w;
        for (int i = 0; i < 669; i++) {
            int c = W[i];
            int q = c - 79 - (c > 63) - (c > 92); // entier dans [-44, +45]
            float scale = (i < 408) ? 24.f : (i < 658) ? 20.f : 16.f;
            w[i] = q / scale;
        }
        return w;
    }();

    stop = false;
    Yolah::MoveList root_moves;
    y.moves(root_moves);
    if (root_moves.size() < 2) {
        return root_moves[0]; // coup forcé (ou passe) : réponse instantanée
    }

    // 2) Table de transposition persistante par thread (1M entrées = 16 Mo)
    struct TTEntry {
        uint64_t key;
        int16_t  val;
        uint16_t best_move;
        int8_t   depth;
        int8_t   flag; // 1 = exact, 2 = borne inf (beta), 3 = borne sup (alpha)
    };
    thread_local std::vector<TTEntry> tt(1 << 20);

    // Outils bitboard basés sur les primitives natives de Yolah
    auto grow8 = shift_all_directions;
    auto flood = [&](uint64_t seed, uint64_t free_sq) {
        uint64_t reach = seed, prev = 0;
        while (reach != prev) {
            prev = reach;
            reach |= grow8(reach) & free_sq;
        }
        return reach & free_sq;
    };

    // 3) Solveur exact de région solo (plus long chemin de coups de dame)
    auto solve_solo = [&](auto&& self, uint64_t pieces, uint64_t free_sq,
                          int& node_budget) -> int {
        int best = 0;
        const int target = std::popcount(free_sq);
        for (uint64_t x = pieces; free_sq && node_budget > 0 && x; x &= x - 1) {
            Square from = lsb(x);
            uint64_t slides = attacks_bb(from, ~free_sq) & free_sq;
            for (; slides && --node_budget > 0; slides &= slides - 1) {
                Square to = lsb(slides);
                uint64_t next_p = pieces ^ (1ULL << from) ^ (1ULL << to);
                uint64_t next_f = free_sq ^ (1ULL << to);
                best = std::max(best, 1 + self(self, next_p, next_f, node_budget));
                if (best == target) return best; // optimum absolu atteint
            }
        }
        return best;
    };

    // 4) Fonction d'évaluation (solveur exact si découplé, sinon MLP 16->24->10->1)
    auto eval = [&]() -> int16_t {
        int stm = y.nb_plies() & 1;
        int score_diff = y.score(stm);
        uint64_t us    = y.bitboard(stm);
        uint64_t them  = y.bitboard(1 - stm);
        uint64_t holes = y.empty_bitboard();
        uint64_t occ   = us | them | holes;
        uint64_t free_sq = ~occ;

        uint64_t reach_u = flood(us, free_sq);
        uint64_t reach_t = flood(them, free_sq);
        uint64_t shared  = reach_u & reach_t;
        uint64_t solo_u  = reach_u & ~reach_t;
        uint64_t solo_t  = reach_t & ~reach_u;

        // Fin de partie découplée : résolution exacte si régions <= 12 cases
        if (!shared && std::popcount(solo_u) <= 12 && std::popcount(solo_t) <= 12) {
            int budget_u = 192, budget_t = 192;
            int rem_u = solve_solo(solve_solo, us & grow8(solo_u), solo_u, budget_u);
            int rem_t = solve_solo(solve_solo, them & grow8(solo_t), solo_t, budget_t);
            if (budget_u > 0 && budget_t > 0) {
                int final_diff = score_diff + rem_u - rem_t;
                return final_diff ? (final_diff > 0 ? 24500 : -24500) + final_diff : 0;
            }
        }

        // Voronoï simultané en 8-connexité (front d'onde bitboard)
        uint64_t inf_u = us, inf_t = them, front_u = us, front_t = them, neut = 0;
        while (front_u | front_t) {
            uint64_t seen   = inf_u | inf_t | neut;
            uint64_t next_u = grow8(front_u) & free_sq & ~seen;
            uint64_t next_t = grow8(front_t) & free_sq & ~seen;
            uint64_t both   = next_u & next_t;
            neut   |= (grow8(neut) & free_sq & ~seen) | both;
            front_u = next_u & ~both; inf_u |= front_u;
            front_t = next_t & ~both; inf_t |= front_t;
        }

        // Mobilité de dame (magic bitboards) et santé des pièces (libertés)
        int mob[2] = {0, 0}, lib_diff = 0, trap_diff = 0;
        uint64_t qreach[2] = {0, 0};
        for (int side = 0; side < 2; side++) {
            int sign = (side == 0) ? 1 : -1;
            for (uint64_t x = (side == 0 ? us : them); x; x &= x - 1) {
                uint64_t att = attacks_bb(lsb(x), occ) & free_sq;
                qreach[side] |= att;
                mob[side]    += std::popcount(att);
                int libs      = std::popcount(grow8(x & -x) & free_sq);
                lib_diff     += sign * libs;
                trap_diff    += sign * (libs <= 1);
            }
        }

        // Construction des 16 features normalisées
        float phase = std::popcount(holes) / 56.f;
        float inf_d = float(std::popcount(inf_u & free_sq) - std::popcount(inf_t & free_sq));
        float solo_d = float(std::popcount(solo_u) - std::popcount(solo_t));
        float x[16] = {
            score_diff / 8.f,
            phase,
            float((mob[0] == 0) - (mob[1] == 0)),
            (mob[0] - mob[1]) / 24.f,
            (mob[0] + mob[1]) / 48.f,
            (std::popcount(qreach[0] & ~qreach[1]) - std::popcount(qreach[1] & ~qreach[0])) / 20.f,
            (std::popcount(qreach[0]) - std::popcount(qreach[1])) / 24.f,
            inf_d / 24.f,
            solo_d / 24.f,
            (std::popcount(inf_u & shared) - std::popcount(inf_t & shared)) / 20.f,
            lib_diff / 12.f,
            trap_diff / 4.f,
            (std::popcount(us & grow8(shared)) - std::popcount(them & grow8(shared))) / 4.f,
            solo_d * phase / 20.f,
            inf_d  * phase / 20.f,
            score_diff * phase / 8.f
        };

        // Passe avant du MLP 16 -> 24 -> 10 -> 1 (Clipped-ReLU [0,1] + tanh)
        float h1[24];
        for (int j = 0; j < 24; j++) {
            float acc = weights[384 + j];
            for (int i = 0; i < 16; i++) acc += weights[j * 16 + i] * x[i];
            h1[j] = std::clamp(acc, 0.f, 1.f);
        }
        float out = weights[668];
        for (int j = 0; j < 10; j++) {
            float acc = weights[648 + j];
            for (int i = 0; i < 24; i++) acc += weights[408 + j * 24 + i] * h1[i];
            out += weights[658 + j] * std::clamp(acc, 0.f, 1.f);
        }
        return int16_t(std::tanh(out) * 10000.f);
    };

    // 5) Recherche PVS + LMR + TT + Killer + History
    auto deadline = std::chrono::steady_clock::now()
                  + std::chrono::microseconds(thinking_time);
    bool timeout = false;
    uint64_t nodes = 0;
    uint16_t killer[128] = {};
    int history[4096] = {};

    auto alphabeta = [&](auto&& self, int depth, int16_t alpha, int16_t beta,
                         int ply, uint64_t hash) -> int16_t {
        if (!(++nodes & 2047) && (stop || std::chrono::steady_clock::now() >= deadline))
            timeout = true;
        if (timeout) return 0;

        if (y.game_over()) {
            int16_t diff = y.score(y.nb_plies() & 1);
            return diff ? (diff > 0 ? 25000 : -25000) + diff : 0;
        }

        int16_t alpha0 = alpha;
        TTEntry& entry = tt[hash & 0xfffff];
        uint16_t tt_move = 0;
        if (entry.key == hash) {
            tt_move = entry.best_move;
            if (entry.depth >= depth) {
                if (entry.flag == 1) return entry.val;
                if (entry.flag == 2) alpha = std::max(alpha, entry.val);
                else                 beta  = std::min(beta,  entry.val);
                if (alpha >= beta) return entry.val;
            }
        }
        if (depth == 0) {
            int16_t v = eval();
            entry = {hash, v, 0, 0, 1};
            return v;
        }

        Yolah::MoveList moves;
        y.moves(moves);
        int n = int(moves.size()), scores[100];
        int stm = y.nb_plies() & 1;
        for (int i = 0; i < n; i++) {
            uint16_t raw = moves[i].raw();
            scores[i] = (raw == tt_move)     ? (1 << 28)
                      : (raw == killer[ply]) ? (1 << 27)
                                             : history[raw];
        }

        int16_t best_val = -31000;
        Move best_move = moves[0];
        for (int i = 0; i < n; i++) {
            // Tri par sélection incrémental (optimal en cas de coupure bêta rapide)
            for (int j = i + 1; j < n; j++) {
                if (scores[j] > scores[i]) {
                    std::swap(moves[i], moves[j]);
                    std::swap(scores[i], scores[j]);
                }
            }
            Move m = moves[i];
            uint64_t next_hash = zobrist::update(hash, stm, m);
            y.play(m);
            int16_t v;
            if (i == 0) {
                v = -self(self, depth - 1, -beta, -alpha, ply + 1, next_hash);
            } else {
                int red = (depth >= 3 && i >= 3) + (depth >= 5 && i >= 10);
                v = -self(self, depth - 1 - red, -alpha - 1, -alpha, ply + 1, next_hash);
                if (v > alpha && red > 0)
                    v = -self(self, depth - 1, -alpha - 1, -alpha, ply + 1, next_hash);
                if (v > alpha && v < beta)
                    v = -self(self, depth - 1, -beta, -alpha, ply + 1, next_hash);
            }
            y.undo(m);
            if (timeout) return 0;

            if (v > best_val) {
                best_val = v;
                best_move = m;
                if (v > alpha) {
                    alpha = v;
                    if (alpha >= beta) {
                        killer[ply] = m.raw();
                        history[m.raw()] += depth * depth;
                        break;
                    }
                }
            }
        }

        int8_t flag = (best_val <= alpha0) ? 3 : (best_val >= beta) ? 2 : 1;
        entry = {hash, best_val, best_move.raw(), int8_t(depth), flag};
        return best_val;
    };

    // 6) Approfondissement itératif jusqu'à la limite de temps ou victoire prouvée
    Move best = root_moves[0];
    uint64_t root_hash = zobrist::hash(y);
    for (int d = 1; d <= 56; d++) {
        int16_t v = alphabeta(alphabeta, d, -30000, 30000, 0, root_hash);
        if (timeout) break;
        TTEntry& e = tt[root_hash & 0xfffff];
        if (e.key == root_hash && e.best_move) best = Move(e.best_move);
        if (std::abs(v) > 24000) break;
    }
    return best;
}
*/
