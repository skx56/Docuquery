import networkx as nx
from langchain_core.prompts import ChatPromptTemplate


def build_knowledge_graph(triples):
    graph = nx.MultiDiGraph()
    for subject, relation, obj in triples:
        graph.add_edge(subject, obj, key=relation)
    return graph


def traverse_graph_for_answer(graph, start, relations):
    nodes = {start}
    for relation in relations:
        nodes = {
            v
            for _, v, key in graph.out_edges(list(nodes), keys=True)
            if key == relation
        }
    return sorted(nodes)


def extract_entities_with_llm(text: str, llm) -> str:
    extraction_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert at extracting knowledge graph elements from text.

Given a text, extract:
1. ENTITIES: People, organizations, places, concepts
2. RELATIONSHIPS: How entities are connected

Output in this exact format:
ENTITIES:
- [TYPE] Name: description

RELATIONSHIPS:
- Source --[RELATION]--> Target

Be specific about relationship types (WORKS_FOR, MANAGES, LOCATED_IN, etc.)""",
            ),
            (
                "human",
                """Extract entities and relationships from this text:

{text}""",
            ),
        ]
    )

    chain = extraction_prompt | llm
    return chain.invoke({"text": text}).text
