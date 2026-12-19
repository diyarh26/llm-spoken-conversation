"""
Where do backchannels sit: alone in a turn (a real listener turn) or at the start of a
longer turn ("Yeah, totally. I think ...")?

The dialogue-act tagger gives C1 about 9% backchannel units, yet C1 has almost no
listener-only turns. This script shows where those backchannels are, with ONE unit
definition applied to humans and LLMs alike.

Units
-----
* ``sentence``: every turn (human or generated) is split with
  ``analysis.dialogue_acts.sentence_units``: a new unit starts after ``.``, ``!`` or ``?``
  followed by whitespace and a capital letter or digit (optionally after an opening quote
  or bracket). This is the splitter the dialogue-act analysis applies to generated turns.
* ``native`` (humans only): one unit per Switchboard utterance row (the corpus's own
  slash-units), the unit the gold act tags are attached to.

A unit is a *backchannel unit* when, once trimmed, it consists only of listener-feedback
tokens (``BACKCHANNEL_STANDALONE_FULL``: uh-huh, okay, oh, yeah, right, mm-hmm, i see,
sure). The same test is used for the listener-gap analysis.

Position of each backchannel (step 3)
-------------------------------------
* ``standalone``: the whole turn is backchannel units only.
* ``opener``: the backchannel unit is the first unit of a longer turn.
* ``inside``: a backchannel unit later in a longer turn (reported so the shares add up).

Turn-start view (lexicon, unit-free)
------------------------------------
LLMs often write "Yeah, totally." or "Oh, I love that." as their first sentence. Such a
sentence is not a backchannel *unit* (it has more words), but a tagger may still call it a
backchannel. So every turn that BEGINS with a listener token is also classified:
``standalone`` (the turn is nothing more) or ``opener`` (the speaker carries on).

Humans: the 50 topic-matched Switchboard conversations (generation/target_ids.json); the
gold ``b`` (backchannel) tag is reported as a cross-check. Only numbers are written.

    python analysis/backchannel_position.py
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import re
import sys
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.dialogue_acts import sentence_units
from analysis.evaluate_generated import (
    BACKCHANNEL_PHRASES,
    BACKCHANNEL_STANDALONE_FULL,
    load_conversations,
)
from analysis.swda import clean_text, conversation_no_of, iter_conversation_files

OUT_DIR = ROOT / "results_workshop" / "backchannel_position"
SOURCES = [
    ("Vicuna", ROOT / "data" / "generated"),
    ("Qwen", ROOT / "data" / "generated_workshop" / "qwen35-9b"),
]
_TOKENS = "|".join(phrase for _, phrase in BACKCHANNEL_PHRASES)
STARTS_WITH_BC = re.compile(rf"^\s*(?:{_TOKENS})\b", re.I)


def is_bc_unit(text: str) -> bool:
    return bool(BACKCHANNEL_STANDALONE_FULL.match(text))


def gold_base(tag: str) -> str:
    return re.split(r"[\^(@*,;]", tag.strip(), maxsplit=1)[0].strip()


def human_turns(target_ids: set[int]) -> list[list[tuple[str, list[str], list[str]]]]:
    """Per conversation: [(speaker, native units, gold base tags)], with consecutive
    same-speaker rows merged into one turn (as analysis.swda.parse_conversation does)."""
    convs = []
    for fp in iter_conversation_files():
        if conversation_no_of(fp) not in target_ids:
            continue
        turns: list[tuple[str, list[str], list[str]]] = []
        with open(fp, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                spk, txt = row["caller"].strip(), clean_text(row["text"])
                if not txt:
                    continue
                tag = gold_base(row.get("act_tag", ""))
                if turns and turns[-1][0] == spk:
                    turns[-1][1].append(txt)
                    turns[-1][2].append(tag)
                else:
                    turns.append((spk, [txt], [tag]))
        convs.append(turns)
    if len(convs) != len(target_ids):
        raise RuntimeError(f"found {len(convs)}/{len(target_ids)} Switchboard conversations")
    return convs


def unit_positions(turn_units: list[list[str]], flags: list[list[bool]]) -> Counter:
    """Count units, backchannel units, and each backchannel's position."""
    c: Counter = Counter()
    for units, bc in zip(turn_units, flags, strict=True):
        c["units"] += len(units)
        c["turns"] += 1
        if not any(bc):
            continue
        c["bc_units"] += sum(bc)
        if all(bc):
            c["standalone"] += sum(bc)
        else:
            c["opener"] += int(bc[0])
            c["inside"] += sum(bc[1:])
    return c


def turn_start(turn_texts: list[str]) -> Counter:
    c: Counter = Counter()
    for text in turn_texts:
        c["turns"] += 1
        if STARTS_WITH_BC.match(text):
            c["start_standalone" if is_bc_unit(text) else "start_opener"] += 1
    return c


def row_for(label: str, n_conv: int, units: Counter, start: Counter) -> dict:
    bc = units["bc_units"]
    started = start["start_standalone"] + start["start_opener"]

    def pct(a: float, b: float) -> float | None:
        return round(100 * a / b, 1) if b else None

    return {
        "source": label,
        "n_conversations": n_conv,
        "n_turns": units["turns"],
        "n_units": units["units"],
        "bc_units_pct_of_units": pct(bc, units["units"]),
        "bc_standalone_pct": pct(units["standalone"], bc),
        "bc_opener_pct": pct(units["opener"], bc),
        "bc_inside_pct": pct(units["inside"], bc),
        "turns_starting_with_bc_pct": pct(started, start["turns"]),
        "start_standalone_pct": pct(start["start_standalone"], started),
        "start_opener_pct": pct(start["start_opener"], started),
        "listener_only_turns_pct": pct(start["start_standalone"], start["turns"]),
    }


def main(argv: list[str] | None = None) -> None:
    from generation.sampling import load_target_ids

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=pathlib.Path, default=OUT_DIR)
    args = ap.parse_args(argv)

    rows = []
    humans = human_turns(set(load_target_ids()))
    texts = [[" ".join(u) for _, u, _ in conv] for conv in humans]
    start = sum((turn_start(t) for t in texts), Counter())

    native = Counter()
    gold = Counter()
    sent = Counter()
    for conv in humans:
        native += unit_positions(
            [u for _, u, _ in conv], [[is_bc_unit(x) for x in u] for _, u, _ in conv]
        )
        gold += unit_positions(
            [u for _, u, _ in conv], [[g == "b" for g in gl] for _, _, gl in conv]
        )
        sunits = [sentence_units(" ".join(u)) for _, u, _ in conv]
        sent += unit_positions(sunits, [[is_bc_unit(x) for x in s] for s in sunits])
    rows.append(row_for("Humans (sentence units)", len(humans), sent, start))
    rows.append(row_for("Humans (Switchboard units, lexicon)", len(humans), native, start))
    rows.append(row_for("Humans (Switchboard units, gold 'b' tag)", len(humans), gold, start))

    for model, folder in SOURCES:
        by: dict[str, list[dict]] = {}
        for conv in load_conversations(folder):
            by.setdefault(conv["condition"], []).append(conv)
        for cond in sorted(by):
            units, st = Counter(), Counter()
            for conv in by[cond]:
                tt = [t for _, t in conv["turns"] if t.strip()]
                su = [sentence_units(t) for t in tt]
                units += unit_positions(su, [[is_bc_unit(x) for x in s] for s in su])
                st += turn_start(tt)
            rows.append(row_for(f"{model} {cond}", len(by[cond]), units, st))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "backchannel_position.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys = [
        "source",
        "bc_units_pct_of_units",
        "bc_standalone_pct",
        "bc_opener_pct",
        "bc_inside_pct",
        "turns_starting_with_bc_pct",
        "start_standalone_pct",
        "start_opener_pct",
        "listener_only_turns_pct",
    ]
    print("\t".join(keys))
    for r in rows:
        print("\t".join(str(r[k]) for k in keys))
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
