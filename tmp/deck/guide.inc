// Fitted by cluster/fit_guide.py on 6103 positions of the alpha-beta with the network.
const float GUIDE[4][NF] = {
    {0.1753f, -0.2844f, 0.4199f, -0.3384f, 0.4884f, -0.4523f, 0.9775f, -0.6745f, 0.1823f, -0.4929f},   // 383 positions apart: the move played has probability 0.053 (uniform 0.022), first 23 %
    {0.2439f, -0.2505f, 0.2199f, -0.2232f, 0.4108f, -0.1026f, 0.4937f, -0.9896f, 0.1016f, -0.1297f},   // 305 positions apart: the move played has probability 0.076 (uniform 0.042), first 23 %
    {0.3110f, -0.2308f, 0.1570f, -0.1945f, 0.8193f, -0.2819f, 0.3466f, -0.5747f, 0.0302f, -0.1848f},   // 305 positions apart: the move played has probability 0.120 (uniform 0.098), first 27 %
    {0.1923f, -0.1362f, -0.0173f, -0.0534f, 1.0602f, -1.7641f, 0.4117f, -0.5413f, 0.0755f, 0.0501f},   // 229 positions apart: the move played has probability 0.261 (uniform 0.250), first 41 %
};
