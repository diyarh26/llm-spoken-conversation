from analysis.backchannel_position import is_bc_unit, turn_start, unit_positions
from analysis.dialogue_acts import sentence_units


def test_bc_unit_detection():
    assert is_bc_unit("Uh-huh.")
    assert is_bc_unit("Yeah, right.")
    assert not is_bc_unit("Yeah, totally.")


def test_unit_positions_standalone_opener_inside():
    turns = [["Uh-huh."], ["Yeah.", "I think so too."], ["Well.", "Right."]]
    flags = [[is_bc_unit(u) for u in t] for t in turns]
    c = unit_positions(turns, flags)
    assert (c["standalone"], c["opener"], c["inside"], c["bc_units"]) == (1, 1, 1, 3)


def test_turn_start_counts_llm_style_opener():
    c = turn_start(["Yeah, totally. I think it is great.", "Uh-huh.", "I agree."])
    assert (c["start_standalone"], c["start_opener"], c["turns"]) == (1, 1, 3)


def test_sentence_units_split_llm_opener():
    assert sentence_units("Yeah, totally. I think so.") == ["Yeah, totally.", "I think so."]
