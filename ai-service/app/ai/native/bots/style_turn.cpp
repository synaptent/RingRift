// One turn of a style of play, called like "tree turn": style_turn BOARD TARGET TYPE LEVEL SEED [SECONDS [CLOCK]]
// SECONDS of processor time after which it looks no further ahead; the turn it then has is played.
// CLOCK: seconds on the clock for the whole turn, however busy the computer is; the best turn found by then is played.
// BOARD s8 or h4, 24 rings each, points, a claim must leave a stack. Positions "BOARD | P1,P2" on stdin, the answer for the last one.
#define main styles_main
#include "styles.cpp"
#undef main
int main(int ac, char** av) {
    if (ac < 6 || ac > 8 || !okStyle(atoi(av[3]))) return 2;
    if (ac > 6) LIMIT = atof(av[6]);
    if (ac > 7) WALL = atof(av[7]);
    setBoard(av[1]);
    VC.clear();
    for (int c = 0; c < 64; c++) if (VALID >> c & 1) VC.push_back(c);
    RU = {2, atoi(av[2]), 24, "turn"};
    RU.ta = 3;
    QL = ~0ULL;  // no win at once is missed
    std::string l;
    S s;
    bool any = false;
    while (std::getline(std::cin, l)) {
        size_t k = l.find(" | ");
        if (k == std::string::npos) continue;
        S n = parse(l.substr(0, k));
        int a, b;
        if (sscanf(l.c_str() + k + 3, "%d,%d", &a, &b) != 2) return 3;
        n.pt[0] = a;
        n.pt[1] = b;
        if (any) memcpy(n.ct, s.ct, sizeof(n.ct));
        readReal(n, l.c_str() + k);
        s = n;
        any = true;
        lpsStart(s);
        if (s.win >= 0) { puts("OVER"); return 0; }
    }
    if (!any) return 4;
    Rng r{mix(atoll(av[5]))};
    Cand c = turnOf(s, atoi(av[3]), atoi(av[4]), r);
    printf("%s | %d,%d | %s\n", dump(c.s).c_str(), c.s.pt[0], c.s.pt[1], pstr(c.p).c_str());
}
