from operator import iadd
from typing import Annotated, List, TypedDict, Union


class NeighbourGraphState(TypedDict):
    target_function: dict
    candidates: List[dict]
    neighbours: Annotated[List[bool], iadd]
    reasons: Annotated[List[str], iadd]
