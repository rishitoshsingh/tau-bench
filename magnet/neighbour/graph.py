import os
import sys

from dotenv import load_dotenv

load_dotenv()

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from langgraph.graph import END, START, StateGraph
from magnet.neighbour.consts import NEIGHBOUR_CATEGORIZER
from magnet.neighbour.nodes.neighbour_categorizer import neighbour_categorizer_node
from magnet.neighbour.state import NeighbourGraphState

categorizer_workflow = StateGraph(NeighbourGraphState)
categorizer_workflow.add_node(NEIGHBOUR_CATEGORIZER, neighbour_categorizer_node)
categorizer_workflow.add_edge(START, NEIGHBOUR_CATEGORIZER)
categorizer_workflow.add_edge(NEIGHBOUR_CATEGORIZER, END)


neighbour_categorizing_graph = categorizer_workflow.compile()

if __name__ == "__main__":
    img_data = neighbour_categorizing_graph.get_graph().draw_mermaid_png()
    with open("neighbour_categorizing.png", "wb") as f:
        f.write(img_data)
