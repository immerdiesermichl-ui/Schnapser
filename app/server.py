"""Schnapsen web app: play Bummerls against the trained AI.

Run:  .venv/bin/python app/server.py   then open http://localhost:8765
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from schnapsen.bots import HeuristicBot, NetBot, RandomBot  # noqa: E402
from schnapsen.elo import expected, update  # noqa: E402
from schnapsen.engine import (CLOSE, EXCHANGE, MELD, RANK_NAMES, SUIT_NAMES,  # noqa: E402
                              Bummerl, suit, value)
from schnapsen.net import PolicyValueNet  # noqa: E402
from schnapsen.search import SearchBot  # noqa: E402


def card_short(c: int) -> str:
    return f"{SUIT_NAMES[suit(c)]}-{RANK_NAMES[c % 5]}"

MODELS = os.path.join(ROOT, "models")
DATA = os.path.join(ROOT, "data")
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PROFILE = os.path.join(DATA, "profile.json")
HUMAN = 0
AI = 1
LOCK = Lock()
GAMES: dict[str, dict] = {}


# ----------------------------------------------------------------- opponents
def load_elo():
    path = os.path.join(MODELS, "elo.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"players": [{"name": "Random", "elo": 1000, "file": None, "iteration": None},
                        {"name": "Heuristic", "elo": None, "file": None, "iteration": None}],
            "results": []}


def load_levels():
    path = os.path.join(MODELS, "levels.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["levels"]
    return []


def opponents():
    elo = load_elo()
    levels = [{"name": lv["name"], "elo": lv["elo"], "file": lv["file"], "iteration": None,
               "search": lv.get("search"), "level": i + 1, "source": lv["source"]}
              for i, lv in enumerate(load_levels())]
    players = levels + [p for p in elo["players"] if not p["name"].startswith("Early-")]
    # also offer checkpoints that were trained but not yet rated
    rated = {p["file"] for p in players if p["file"]}
    if os.path.isdir(MODELS):
        for f in sorted(os.listdir(MODELS)):
            if f.startswith("ckpt_") and f.endswith(".npz") and f not in rated:
                it = int(f[5:9])
                players.append({"name": f"AI-{it:04d}", "elo": None, "file": f, "iteration": it})
    return players


def make_agent(name: str):
    for p in opponents():
        if p["name"] == name:
            if name == "Random":
                return RandomBot(int(time.time())), p
            if name == "Heuristic":
                return HeuristicBot(), p
            net = PolicyValueNet.load(os.path.join(MODELS, p["file"]))
            if p.get("search"):
                return SearchBot(net, name, worlds=p["search"], seed=int(time.time())), p
            return NetBot(net, name), p
    raise ValueError(f"unknown opponent {name}")


_ADVISOR = {}


def advisor() -> SearchBot:
    """Search AI built on the best-rated network; used for hints on the human's moves."""
    if "bot" not in _ADVISOR:
        nets = [p for p in opponents() if p.get("file") and p.get("elo") is not None]
        if nets:
            best = max(nets, key=lambda p: p["elo"])["file"]
        else:
            best = sorted(f for f in os.listdir(MODELS) if f.startswith("ckpt_"))[-1]
        _ADVISOR["bot"] = SearchBot(PolicyValueNet.load(os.path.join(MODELS, best)), "advisor",
                                    worlds=256, seed=7)
    return _ADVISOR["bot"]


def action_label(a: int, trump: int) -> str:
    if a < MELD:
        return card_short(a)
    if a < EXCHANGE:
        c = a - MELD
        return f"Meld {40 if suit(c) == trump else 20} + {card_short(c)}"
    return "Exchange trump Unter" if a == EXCHANGE else "Close talon"


def hint(g):
    b: Bummerl = g["bummerl"]
    d = b.deal
    if d.done or d.to_move != HUMAN:
        raise ValueError("not your turn")
    res = advisor().analyze(d, HUMAN, b.remaining)
    moves = [{"action": a, "label": action_label(a, d.trump), "policy": round(res["policy"][a], 4),
              "value": round(res["values"][a], 3), "best_share": round(res["best_share"][a], 4),
              "confidence": round(res["confidence"][a], 4)}
             for a in d.legal_actions()]
    moves.sort(key=lambda m: (-m["value"], -m["confidence"], -m["policy"]))
    return {"moves": moves, "method": res["method"]}


# ------------------------------------------------------------------- profile
def load_profile():
    if os.path.exists(PROFILE):
        with open(PROFILE) as f:
            return json.load(f)
    return {"elo": 1200.0, "bummerls_played": 0, "bummerls_won": 0, "deals_played": 0,
            "deals_won": 0, "history": []}


def save_profile(p):
    os.makedirs(DATA, exist_ok=True)
    with open(PROFILE, "w") as f:
        json.dump(p, f, indent=1)


# ---------------------------------------------------------------- game logic
def ai_move(g):
    """Let the AI act until it is the human's turn or the deal is over."""
    b: Bummerl = g["bummerl"]
    d = b.deal
    while not d.done and d.to_move == AI:
        a = g["agent"].act_batch([(d, AI, b.remaining)])[0]
        d.step(a)


def describe(ev, d):
    who = "You" if ev.get("player") == HUMAN else "AI"
    t = ev["type"]
    if t == "exchange":
        return f"{who} exchanged the trump Unter for {card_short(ev['card'])}."
    if t == "close":
        return f"{who} closed the talon (Zudrehen)."
    if t == "meld":
        kind = "Vierziger (40)" if ev["points"] == 40 else "Zwanziger (20)"
        return f"{who} melded a {kind} in {SUIT_NAMES[ev['suit']]}."
    if t == "lead":
        return f"{who} led {card_short(ev['card'])}."
    if t == "follow":
        return f"{who} played {card_short(ev['card'])}."
    if t == "trick":
        w = "You" if ev["winner"] == HUMAN else "AI"
        pts = value(ev["cards"][0]) + value(ev["cards"][1])
        return f"{w} won the trick ({pts} points)."
    if t == "end":
        w = "You win" if ev["winner"] == HUMAN else "AI wins"
        return f"{w} the deal: {ev['game_points']} game point(s) — {ev['reason']}."
    return t


def view(g):
    b: Bummerl = g["bummerl"]
    d = b.deal
    hand = sorted(d.hands[HUMAN], key=lambda c: (suit(c), -value(c)))
    acts = d.legal_actions() if (d.to_move == HUMAN and not d.done) else []
    trick = None
    if d.lead_card is not None:
        trick = {"leader": "you" if d.leader == HUMAN else "ai", "lead": d.lead_card}
    last = None
    if d.last_trick:
        leader, lc, fc, w = d.last_trick
        last = {"leader": "you" if leader == HUMAN else "ai", "lead": lc, "follow": fc,
                "winner": "you" if w == HUMAN else "ai"}
    deal_over = d.done
    reveal = None
    if deal_over:
        reveal = sorted(d.hands[AI], key=lambda c: (suit(c), -value(c)))
    return {
        "id": g["id"],
        "opponent": g["opponent"],
        "hand": hand,
        "legal": acts,
        "trump": d.trump,
        "trump_card": d.trump_card,
        "talon": len(d.stock),
        "closed": None if d.closed_by is None else ("you" if d.closed_by == HUMAN else "ai"),
        "strict": d.strict(),
        "trick": trick,
        "last_trick": last,
        "ai_cards": len(d.hands[AI]),
        "ai_known": [{"card": c, "why": d.known_why[AI].get(c, "seen")} for c in sorted(d.known[AI])],
        "score": {"you": d.score(HUMAN), "ai": d.score(AI)},
        "pending_marriage": {"you": d.marriage_points[HUMAN] if d.tricks[HUMAN] == 0 else 0,
                             "ai": d.marriage_points[AI] if d.tricks[AI] == 0 else 0},
        "tricks": {"you": d.tricks[HUMAN], "ai": d.tricks[AI]},
        "your_turn": d.to_move == HUMAN and not d.done,
        "forehand": "you" if d.forehand == HUMAN else "ai",
        "log": [describe(e, d) for e in d.log],
        "deal_over": deal_over,
        "deal_result": None if not deal_over else {
            "winner": "you" if d.winner == HUMAN else "ai", "game_points": d.game_points,
            "reason": d.end_reason},
        "ai_hand_revealed": reveal,
        "remaining": {"you": b.remaining[HUMAN], "ai": b.remaining[AI]},
        "deal_no": b.deal_idx + 1,
        "bummerl_over": g.get("bummerl_over", False),
        "bummerl_result": g.get("bummerl_result"),
    }


def finish_deal(g):
    """Book the finished deal; returns nothing. Bummerl end updates the Elo."""
    b: Bummerl = g["bummerl"]
    d = b.deal
    if g.get("booked") == b.deal_idx:
        return
    g["booked"] = b.deal_idx
    prof = load_profile()
    prof["deals_played"] += 1
    prof["deals_won"] += int(d.winner == HUMAN)
    # Compute Bummerl status without advancing (so the finished deal stays visible).
    rem = list(b.remaining)
    rem[d.winner] -= d.game_points
    if rem[d.winner] <= 0:
        won = d.winner == HUMAN
        schneider = rem[1 - d.winner] == 7
        ai_elo = g["opponent"]["elo"]
        before = prof["elo"]
        if ai_elo is not None:
            n = prof["bummerls_played"]
            k = 40 if n < 10 else 24
            prof["elo"] = update(before, ai_elo, 1.0 if won else 0.0, k=k)
        prof["bummerls_played"] += 1
        prof["bummerls_won"] += int(won)
        prof["history"].append({
            "time": time.strftime("%Y-%m-%d %H:%M"), "opponent": g["opponent"]["name"],
            "opponent_elo": ai_elo, "won": won, "schneider": schneider,
            "elo_before": round(before, 1), "elo_after": round(prof["elo"], 1),
            "expected": None if ai_elo is None else round(expected(before, ai_elo), 3)})
        g["bummerl_over"] = True
        g["bummerl_result"] = {"winner": "you" if won else "ai", "schneider": schneider,
                               "elo_before": round(before, 1), "elo_after": round(prof["elo"], 1),
                               "rated": ai_elo is not None}
    save_profile(prof)


def new_game(opponent_name: str):
    agent, meta = make_agent(opponent_name)
    gid = uuid.uuid4().hex[:12]
    b = Bummerl(seed=random.randrange(1 << 30), first_forehand=random.randint(0, 1))
    g = {"id": gid, "bummerl": b, "agent": agent,
         "opponent": {"name": meta["name"], "elo": meta["elo"]}}
    GAMES[gid] = g
    ai_move(g)
    if b.deal.done:
        finish_deal(g)
    return g


def act(g, a: int):
    d = g["bummerl"].deal
    if d.done or d.to_move != HUMAN or a not in d.legal_actions():
        raise ValueError("illegal action")
    d.step(a)
    ai_move(g)
    if d.done:
        finish_deal(g)


def next_deal(g):
    b: Bummerl = g["bummerl"]
    if not b.deal.done or g.get("bummerl_over"):
        raise ValueError("deal not finished")
    b.advance()
    ai_move(g)
    if b.deal.done:
        finish_deal(g)


# ---------------------------------------------------------------------- http
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(STATIC, "index.html"), "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path.startswith("/cards/") and self.path[7:-4].isdigit() and self.path.endswith(".png"):
            path = os.path.join(STATIC, "cards", f"{int(self.path[7:-4])}.png")
            if not os.path.exists(path):
                return self._json({"error": "not found"}, 404)
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Cache-Control", "max-age=86400")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/opponents":
            self._json({"opponents": opponents(), "profile": load_profile()})
        elif self.path == "/api/stats":
            log = []
            lp = os.path.join(MODELS, "train_log.jsonl")
            if os.path.exists(lp):
                with open(lp) as f:
                    for line in f:
                        r = json.loads(line)
                        if "vs_heuristic" in r:
                            log.append({"iter": r["iter"], "vs_heuristic": r["vs_heuristic"]})
            self._json({"elo": load_elo(), "training": log, "profile": load_profile()})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            with LOCK:
                if self.path == "/api/new":
                    g = new_game(body["opponent"])
                elif self.path == "/api/hint":
                    return self._json(hint(GAMES[body["id"]]))
                else:
                    g = GAMES[body["id"]]
                    if self.path == "/api/act":
                        act(g, int(body["action"]))
                    elif self.path == "/api/next":
                        next_deal(g)
                    elif self.path != "/api/state":
                        return self._json({"error": "not found"}, 404)
                self._json(view(g))
        except (ValueError, KeyError) as e:
            self._json({"error": str(e)}, 400)


def main():
    port = int(os.environ.get("PORT", 8765))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Schnapsen app running on http://localhost:{port}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
