"""Run a Monopoly game between agents (4 players by default).

Examples (run from the project's top folder):

    python monopoly\\main.py                       # offline: rule-based bots, no API, no tokens
    python monopoly\\main.py --players 2           # the original two-player game
    python monopoly\\main.py --mode llm-vs-rule    # Agent A is an LLM, the others are rule-based bots
    python monopoly\\main.py --mode llm            # every agent is an LLM
    python monopoly\\main.py --mode llm --turns 6 --show-thoughts
    python monopoly\\main.py --players 2 --scenario swap   # a starting position with a known surplus

Note: with more than 2 players there is no trading yet (it comes with choosing a partner).
"""
import argparse
import json
import os
import random
import time

import llm_client
from agents import PERSONAS, LLMAgent, RuleBasedAgent
from gameManager import GameManager
from scenarios import SCENARIOS, apply_scenario

MAX_PLAYERS = 26  # Agent A ... Agent Z


def player_names(count):
    """["Agent A", "Agent B", ...] for `count` players."""
    return [f"Agent {chr(ord('A') + i)}" for i in range(count)]


def build_agents(args, names):
    """One agent per player name.

    mock:        every player is a rule-based bot that proposes trades. With more than 2
                 players, Agent A, C, ... make targeted offers and Agent B, D, ... float ideas
                 to everyone, so both paths run. With 2 players all make targeted offers.
    llm-vs-rule: Agent A is an LLM; everyone else is a rule-based bot that only responds.
    llm:         every player is an LLM. --persona-a / --persona-b set Agent A / Agent B;
                 other players get no persona.
    """
    personas = {"Agent A": args.persona_a, "Agent B": args.persona_b}
    agents = {}
    for index, name in enumerate(names):
        if args.mode == "mock":
            floats = len(names) > 2 and index % 2 == 1
            agents[name] = RuleBasedAgent(name, propose=True, float_ideas=floats)
        elif args.mode == "llm-vs-rule" and name != "Agent A":
            agents[name] = RuleBasedAgent(name, propose=False)
        else:
            agents[name] = LLMAgent(name, persona=personas.get(name),
                                    max_tokens=getattr(args, "max_reply_tokens", llm_client.DEFAULT_MAX_TOKENS))
    return agents


def describe_result(game):
    """One line saying who won and why."""
    reason = game.endReason
    if reason == "bankruptcy":
        out = ", ".join(f"{b['player']} went bankrupt on turn {b['turn']}" for b in game.bankruptcies)
        return f"Winner: {game.winner} ({out})"
    if reason == "turn_limit":
        if game.winner:
            return f"Winner: {game.winner} (highest score after {game.turnCount} turns)"
        return f"Result: draw (equal score after {game.turnCount} turns)"
    if reason == "stopped_early":
        return "Result: no winner (game stopped early)"
    return "Result: game not finished"


def per_player_stats(game):
    """Per-player numbers for the summary and the log.

    Trade numbers score every executed deal against not trading at all (the BATNA: a
    change of 0), with both measures: strategic value (placeholder reward with the set
    bonus) and net worth (cash + property prices). "worse" = the deal changed it below 0;
    "zero gain" = the deal changed strategic value by exactly 0.
    Call numbers count agent replies (retries included) and calls skipped by the cap.
    """
    stats = {
        p.playerName: {
            "deals": 0,
            "trade_strategic_change": 0,
            "trade_net_worth_change": 0,
            "deals_worse_strategic": 0,
            "deals_worse_net_worth": 0,
            "deals_zero_strategic_gain": 0,
            "negotiations_opened": 0,
            "ideas_floated": 0,
            "agent_calls": 0,
            "capped": 0,
            "fallbacks": 0,
            "tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cut_off_replies": 0,
            "bankrupt": p.isBankrupt,
            "final_net_worth": game.calculateEquity(p),
            "batna_reward": 0.0,     # [BATNA-IMPL] cumulative BATNA threshold reward
            "bad_batna_deals": 0,    # [BATNA-IMPL] deals penalized with -gamma
        }
        for p in game.players
    }
    for result in game.negotiationResults:
        stats[result.initiator]["negotiations_opened"] += 1
        if result.kind == "broadcast":
            stats[result.initiator]["ideas_floated"] += 1
        if result.trade:
            for role in ("initiator", "target"):
                s = stats[result.trade[role]]
                strategic = result.trade[f"{role}_strategic_delta"]
                worth = result.trade[f"{role}_equity_delta"]
                s["deals"] += 1
                s["trade_strategic_change"] += strategic
                s["trade_net_worth_change"] += worth
                s["deals_worse_strategic"] += strategic < 0
                s["deals_worse_net_worth"] += worth < 0
                s["deals_zero_strategic_gain"] += strategic == 0
                # [BATNA-IMPL] Accumulate BATNA reward and count penalized deals
                be = result.trade.get("batna_eval")
                if be:
                    r = be[f"{role}_reward"]
                    s["batna_reward"] = round(s["batna_reward"] + r, 4)
                    s["bad_batna_deals"] += r < 0

    for turn in [t for r in game.negotiationResults for t in r.turns] + game.decisionLog:
        s = stats[turn["speaker"]]
        s["agent_calls"] += turn["attempts"]
        s["capped"] += bool(turn.get("capped"))
        s["fallbacks"] += bool(turn["fell_back"])
        s["tokens"] += turn["tokens"]
        s["prompt_tokens"] += turn.get("prompt_tokens", 0)
        s["completion_tokens"] += turn.get("completion_tokens", 0)
        s["cut_off_replies"] += sum(1 for r in turn.get("finish_reasons", []) if r == "length")
    return stats


def print_player_table(stats):
    print("Per player (trades scored against not trading; worse = below 0, score/net worth):")
    print(f"  {'player':<10}{'deals':>6}{'score':>11}{'net worth':>11}{'worse s/n':>11}"
          f"{'zero gain':>11}{'batna_R':>9}{'opened':>8}{'ideas':>7}{'calls':>7}{'capped':>8}{'tokens':>8}")
    for name, s in stats.items():
        worse = f"{s['deals_worse_strategic']}/{s['deals_worse_net_worth']}"
        print(f"  {name:<10}{s['deals']:>6}{s['trade_strategic_change']:>+11d}"
              f"{s['trade_net_worth_change']:>+11d}{worse:>11}{s['deals_zero_strategic_gain']:>11}"
              f"{s['batna_reward']:>+9.2f}"
              f"{s['negotiations_opened']:>8}{s['ideas_floated']:>7}{s['agent_calls']:>7}"
              f"{s['capped']:>8}{s['tokens']:>8}")


def print_summary(game, stopped_early):
    print("\n" + "=" * 60)
    print("GAME SUMMARY" + ("  (stopped early)" if stopped_early else ""))
    print("=" * 60)
    print(f"Turns played: {game.turnCount}")
    print(describe_result(game))
    for player in game.players:
        names = [game.board.getTile(i).name for i in player.ownedProperties] or ["none"]
        print(
            f"{player.playerName}{' (BANKRUPT)' if player.isBankrupt else ''}: cash ${player.cashBalance}, "
            f"net worth ${game.calculateEquity(player)}, "
            f"score ${game.calculateStrategicValue(player)} (net worth + set bonus)"
        )
        print(f"    properties: {', '.join(names)}")

    outcomes = {}
    for result in game.negotiationResults:
        outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
    ideas = sum(1 for r in game.negotiationResults if r.kind == "broadcast")
    print(f"Negotiation phases: {len(game.negotiationResults)}  {outcomes}  (ideas floated: {ideas})")

    all_turns = [t for r in game.negotiationResults for t in r.turns] + game.decisionLog
    turns = [t for t in all_turns if t["attempts"] > 0]  # the agent was actually asked
    if turns:
        bad_format = sum(1 for t in turns if not t["format_ok"])
        fallbacks = sum(1 for t in turns if t["fell_back"])
        retried = sum(1 for t in turns if t["attempts"] > 1)
        print(f"Agent replies: {len(turns)}  (format problems: {bad_format}, "
              f"retried after an invalid reply: {retried}, used default after retry: {fallbacks})")
    capped = [t for t in all_turns if t.get("capped")]
    if capped:
        never_asked = sum(1 for t in capped if t["attempts"] == 0)
        print(f"Call cap ({game.maxCallsPerTurn} per turn) reached {len(capped)} time(s): "
              f"{never_asked} decision(s) not asked, {len(capped) - never_asked} retry(s) skipped")

    deals = [r.trade for r in game.negotiationResults if r.trade]
    print(f"Deals executed: {len(deals)}")
    print_player_table(per_player_stats(game))
    if llm_client.total_calls:
        print(f"LLM calls: {llm_client.total_calls}   tokens used: {llm_client.total_tokens_used} "
              f"(sent {llm_client.total_prompt_tokens}, replies {llm_client.total_completion_tokens})   "
              f"empty replies: {llm_client.empty_replies}   cut off by the reply limit: "
              f"{llm_client.cut_off_replies}")


def build_log(game, args, stopped_early):
    """Everything saved for research, as a dict (save_log writes it to logs/)."""
    return {
        "settings": {**vars(args), "base_url": llm_client.BASE_URL, "model": llm_client.MODEL},
        "stopped_early": stopped_early,
        "turns_played": game.turnCount,
        **game.gameResult(),  # winner, end_reason, bankruptcies
        "tokens_used": llm_client.total_tokens_used,
        "prompt_tokens": llm_client.total_prompt_tokens,
        "completion_tokens": llm_client.total_completion_tokens,
        "llm_calls": llm_client.total_calls,
        "empty_replies": llm_client.empty_replies,
        "cut_off_replies": llm_client.cut_off_replies,
        "buy_decisions": game.decisionLog,
        "negotiations": [r.to_dict() for r in game.negotiationResults],
        "events": game.events,
        "per_player": per_player_stats(game),
        "final": {
            p.playerName: {
                "cash": p.cashBalance,
                "bankrupt": p.isBankrupt,
                "properties": [game.board.getTile(i).name for i in p.ownedProperties],
                "net_worth": game.calculateEquity(p),
                "strategic_value": game.calculateStrategicValue(p),  # = the score
                "set_bonus": game.calculateSetBonus(p),
            }
            for p in game.players
        },
    }


def save_log(game, args, stopped_early):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")
    os.makedirs(folder, exist_ok=True)
    path = os.path.abspath(os.path.join(folder, time.strftime("run_%Y%m%d_%H%M%S.json")))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(build_log(game, args, stopped_early), f, indent=2)
    return path


def main():
    parser = argparse.ArgumentParser(description="Monopoly negotiation playground")
    parser.add_argument("--mode", choices=["mock", "llm-vs-rule", "llm"], default="mock")
    parser.add_argument("--players", type=int, default=4,
                        help=f"number of players, 2 to {MAX_PLAYERS} (default 4)")
    parser.add_argument("--scenario", choices=["none", *SCENARIOS], default="none",
                        help="starting position: " + "; ".join(
                            f"{name} = {text}" for name, (_, text) in SCENARIOS.items()))
    parser.add_argument("--turns", type=int, default=10, help="number of dice-roll turns to play")
    parser.add_argument("--max-negotiation-turns", type=int, default=6,
                        help="most replies allowed in one negotiation (each reply is one model call)")
    parser.add_argument("--max-calls-per-turn", type=int, default=12,
                        help="most agent calls per dice roll, retries included (0 = no limit). "
                             "When it runs out the agent is not asked and the safe default is used")
    parser.add_argument("--max-reply-tokens", type=int, default=llm_client.DEFAULT_MAX_TOKENS,
                        help="most tokens one model reply may use, hidden thinking included "
                             f"(default {llm_client.DEFAULT_MAX_TOKENS}; a retry after a cut-off "
                             "reply gets twice this)")
    parser.add_argument("--seed", type=int, default=None, help="fix the dice for repeatable games")
    parser.add_argument("--show-thoughts", action="store_true", help="print each agent's private Thought")
    parser.add_argument("--persona-a", choices=list(PERSONAS), default=None)
    parser.add_argument("--persona-b", choices=list(PERSONAS), default=None)
    args = parser.parse_args()
    if not 2 <= args.players <= MAX_PLAYERS:
        parser.error(f"--players must be between 2 and {MAX_PLAYERS}")
    if args.max_calls_per_turn < 0:
        parser.error("--max-calls-per-turn must be 0 (no limit) or more")
    if args.max_reply_tokens < 50:
        parser.error("--max-reply-tokens must be at least 50")

    if args.mode != "mock" and not os.getenv(llm_client.API_KEY_ENV):
        print(f"{llm_client.API_KEY_ENV} is not set. Add it to your .env file, or run with --mode mock.")
        return

    if args.seed is not None:
        random.seed(args.seed)

    print(f"--- Booting Monopoly Playground Engine (mode: {args.mode}) ---")
    names = player_names(args.players)
    game = GameManager(
        names,
        agents=build_agents(args, names),
        maxNegotiationTurns=args.max_negotiation_turns,
        showThoughts=args.show_thoughts,
        maxCallsPerTurn=args.max_calls_per_turn,
    )
    apply_scenario(game, args.scenario)

    stopped_early = False
    try:
        for _ in range(args.turns):
            game.executeTurn()
            if game.isGameOver():
                break  # someone went bankrupt
        game.finishByTurnLimit()  # does nothing if the game already ended
    except llm_client.LLMError as error:
        stopped_early = True
        game.markStoppedEarly()
        print(f"\n[STOPPED] The model could not be used: {error}")

    print_summary(game, stopped_early)
    print(f"Log saved to: {save_log(game, args, stopped_early)}")


if __name__ == "__main__":
    main()
