# Schnapser

Austrian **Schnapsen** (20 cards, Bummerl to 7) with a self-taught AI opponent, an Elo
league that tracks how the AI improves during training, and a browser app to play against it.
The rules implemented are in [rules.md](rules.md).

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt   # pillow is only needed to re-cut card images

.venv/bin/python train.py --iterations 3000 --pairs 256 --checkpoint-every 100   # ~35 min
.venv/bin/python evaluate.py                                                    # Elo league
.venv/bin/python train.py --iterations 60 --checkpoint-every 5 --seed 1 --out models/early
.venv/bin/python levels.py                                                      # pick 5 difficulty levels
.venv/bin/python app/server.py                                                  # http://localhost:8765
```

Run the tests with `.venv/bin/python -m pytest -q`.

## How it fits together

| Part | File | What it does |
|---|---|---|
| Game engine | `schnapsen/engine.py` | Dealing, trump, talon, free play vs. Farbzwang/Stichzwang, marriages (20/40, only count after a trick), trump-Unter exchange, closing the talon, going out at 66, last trick, Bummerl with Schneider. |
| Observation | `schnapsen/encode.py` | What one player is allowed to know (own hand, played cards, shown cards, scores). The AI never sees the opponent's hidden cards or the talon. |
| Network | `schnapsen/net.py` | Policy/value MLP in pure numpy (manual backprop, Adam, PPO-clip loss). |
| Bots | `schnapsen/bots.py` | `RandomBot`, a rule-based `HeuristicBot`, and `NetBot` (the AI). |
| Search | `schnapsen/search.py` | Lookahead at play time: samples deals consistent with everything the AI knows (including voids proven by forced following), plays every move to the end with the network, and picks the best average. Once the talon is used up, the rest of the deal is solved exactly with alpha-beta minimax. Optional opponent-model inference (`schnapsen/inference.py`, `inference=4`) weights sampled deals by how plausible the opponent's moves were; it guesses hidden cards better but gave no measurable strength gain, so it is off by default. |
| Training | `train.py` | Self-play PPO: half the games against itself, the rest against past checkpoints and the heuristic bot. Reward = game points won or lost per deal. |
| Elo league | `evaluate.py`, `schnapsen/elo.py` | Each checkpoint plays duplicate Bummerls (same cards, seats swapped) against Random, Heuristic and earlier checkpoints; ratings are a joint Bradley-Terry fit, anchored at Random = 1000. |
| Current Meister | `models/net_v2.npz` | Network fine-tuned from AI-2700 at a lower learning rate (+29 Elo alone); Level 5 is this network with search. Rate extra networks with `evaluate.py --extra NAME=PATH`. |
| Levels | `levels.py` | Rates extra early-training checkpoints in the same league and saves five difficulty levels with well-spread Elo (copied to `models/levels/`, listed in `models/levels.json`), so retraining never overwrites them. |
| App | `app/server.py`, `app/static/index.html` | Play Bummerls against any rated checkpoint or the search AI, with real double-German card images (`app/static/cards/`). Optional AI advice shows, for your own cards, the network's move probabilities and the search's evaluation. Your own Elo is updated after every Bummerl against the opponent's league rating (stored in `data/profile.json`). |

## Simplifications

- Going out ("genug") is automatic as soon as a player has 66, since waiting can never help.
- Illegal moves are not offered, so revoking and false "genug" calls cannot happen.
