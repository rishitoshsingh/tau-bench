from magnet.neighbour.chains.neighbour_categorizing import neighbour_categorizing_chain
from magnet.neighbour.state import NeighbourGraphState


def neighbour_categorizer_node(state: NeighbourGraphState) -> None:
    # print("~" * 5, " neighbour_categorizer_node ", "~" * 5)
    result = neighbour_categorizing_chain.invoke({
        "target_function": state["target_function"],
        "candidate_functions": state["candidates"],
        })
    return {"neighbours": [result.answer], "reasons": [result.reason]}
    