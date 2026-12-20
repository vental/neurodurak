teremok, RTX 3090, 14 CPU limit. Both runs: --canonical --shuffle --opponents net:48,bot1:1,bot4:1, seed 1.
b-long: solver plays the network's endgame (default). Stopped by SIGTERM at 23 min (to switch mode).
n-long: --net-endgame, 120 min, 343,557 steps, 351.8M samples, ~50k decisions/s, GPU avg 35% (max 50).

In-training evals (first rounds of 1024 games vs bot1 / 256 vs bot4), durak share:
b-long  10 min  bot1 18.5±2.4  bot4 57.0±6.1 | 20 min 17.8±2.3 / 53.5±6.1
n-long  10 min  35.4±2.9 / 70.3±5.6 | 20 42.1 / 71.5 | 31 47.7 / 73.8 | 41-62 ~47 / 71-77
        72-114 41.7-46.4 / 66.8-75.0 | 120 min 44.7±3.0 / 70.3±5.6

Offline (evaluate.jsonl; 2048 games vs bot1, 512 vs bot4, same deals; container CPU):
                          endgame: solver        endgame: net
b-long last (23 min)      18.8±1.7 / 55.1±4.3    48.9±2.2 / 76.6±3.7
n-long step30290 (10 min) 18.1±1.7 / 56.4±4.3    36.9±2.1 / 70.7±3.9
n-long step90746 (31 min) 30.6±2.0 / 71.5±3.9    47.7±2.2 / 78.1±3.6
n-long last (120 min)     28.5±2.0 / 67.6±4.1    43.4±2.1 / 70.9±3.9
