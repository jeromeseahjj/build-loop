import tomllib
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parent.parent / "buildloop.toml"


def get_chain_model_settings(chain_name: str) -> tuple[str, str, str]:
    try:
        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing {CONFIG_PATH}. Copy buildloop.example.toml to buildloop.toml."
        ) from error

    chains = config["chains"]
    chain = chains.get(chain_name, {})
    alias = chain.get("model_alias") or chains.get("default_model_alias")

    if not alias:
        raise ValueError(f"No model alias configured for chain {chain_name!r}.")

    model_settings = config["models"].get(alias)
    if model_settings is None:
        raise ValueError(
            f"Chain {chain_name!r} references unknown model alias {alias!r}."
        )

    return (
        model_settings["provider"],
        model_settings["model"],
        model_settings["structured_output_method"],
    )

def get_graph_settings(graph_name: str) -> tuple[str, str | None]:
    try:
        with CONFIG_PATH.open("rb") as config_file:
            config = tomllib.load(config_file)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing {CONFIG_PATH}. Copy buildloop.example.toml to buildloop.toml."
        ) from error

    graphs = config["graphs"]
    graph = graphs.get(graph_name, {})
    alias = graph.get("coding_agent_alias") or graphs.get("default_coding_agent_alias")

    if not alias:
        raise ValueError(f"No model alias configured for graph {graph_name!r}.")

    graph_settings = config["coding_agents"].get(alias)

    if graph_settings is None:
        raise ValueError(
            f"Graph {graph_name!r} references unknown coding agent alias {alias!r}"
        )

    return (
        graph_settings["provider"],
        graph_settings.get("model")
    )