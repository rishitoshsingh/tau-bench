import argparse
import json
import os
import sys
from collections import defaultdict

from neighbour.state import NeighbourGraphState
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import tau_bench.envs.airline.tools as airline_tools
import tau_bench.envs.retail.tools as retail_tools
import tau_bench.envs.telecom.tools as telecom_tools
import tau_bench.envs.telehealth.tools as telehealth_tools


def get_taubench_tools():
    domain = ["airline", "retail", "telecom", "telehealth"]
    tools = defaultdict(list)
    for d_title, d_tools in zip(domain, [airline_tools, retail_tools, telecom_tools, telehealth_tools]):
        for cls in d_tools.ALL_TOOLS:
            tool = {
                "name": cls.__name__,
                "info": cls.get_info(),
            }
            tools[d_title].append(tool)
    # with open("tau_bench_tools.json", "w") as f:
    #     import json
    #     json.dump(tools, f, indent=4)
    return tools

def build_adjacency_matrix(tools):
    from magnet.neighbour.graph import neighbour_categorizing_graph
    from magnet.neighbour.state import NeighbourGraphState
    results = {
        "tools": tools,
        "adjacency_matrix": [],
        "reason_matrix": []
    }
    for tool in tqdm(tools, desc="Finding neighbours"):

        state: NeighbourGraphState = {
            "target_function": tool,
            "candidates": tools,
            "neighbours": [],
            "reasons": []
        }
        response_state = neighbour_categorizing_graph.invoke(state)
        adjacency_list = response_state["neighbours"]
        reason_list = response_state["reasons"]
        results["adjacency_matrix"].append(adjacency_list)
        results["reason_matrix"].append(reason_list)
    return results



def main(model_name, temperature):
    os.environ["model_name"] = model_name
    os.environ["temperature"] = str(temperature)

    tau_tools = get_taubench_tools()
    os.makedirs("output", exist_ok=True)
    for domain, tools in tau_tools.items():
        if domain == "airline":
            continue
        print(f"Building adjacency matrix for domain: {domain} with {len(tools)} tools")
        results = build_adjacency_matrix(tools)
        with open(f"output/{domain}_adjacency_matrix_{model_name}_{temperature}.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f'Adjacency matrix for domain: {domain} saved to output/{domain}_adjacency_matrix_{model_name}_{temperature}.json')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Categorize tasks using LLM models.")
    parser.add_argument("--model", type=str, required=True, choices=['gpt-4o', 'gpt-5', 'gemini-2.0-flash'], help="Model to use for categorization.")
    parser.add_argument("--temperature", type=float, default=0.1, help="Temperature for the model.")
    args = parser.parse_args()
    print(args)
    main(args.model, args.temperature)
