import networkx as nx
import random
import yaml
import numpy as np

class Node():
    def __init__(self, id, type, inputs):
        self.id = id
        self.type = type
        self.inputs = inputs

def save_graph(graph, path):
    with open(path, 'w') as f:
        yaml.dump(graph, f)

def load_graph(path):
    with open(path, 'r') as f:
        return yaml.load(f, Loader=yaml.Loader)

def get_graph_info(graph):
    input_nodes = []
    output_nodes = []
    Nodes = []
    for node in range(graph.number_of_nodes()):
        tmp = list(graph.neighbors(node))
        tmp.sort()
        type = -1
        if node < tmp[0]:
            input_nodes.append(node)
            type = 0
        if node > tmp[-1]:
            output_nodes.append(node)
            type = 1
        Nodes.append(Node(node, type, [n for n in tmp if n < node]))
    return Nodes, input_nodes, output_nodes

def get_skip_graph(nodes, input_nodes, output_nodes, skip_ratio):
    skip_graph = {}
    for node in nodes:
        skip_graph[node.id] = []
        if node.id not in input_nodes and node.id not in output_nodes:
            for neighbor in node.inputs:
                if random.random() < skip_ratio:
                    skip_graph[node.id].append(neighbor)
    return skip_graph

def get_spatiotemporal_skip_graph(nodes, input_nodes, output_nodes, k=4):
    skip_graph = {}
    for node in nodes:
        skip_graph[node.id] = []
        if node.id not in input_nodes and node.id not in output_nodes:
            inputs = sorted(node.inputs)
            if len(inputs) > 0:
                skip_graph[node.id].append(inputs[0])
            if len(inputs) > (k // 2):
                skip_graph[node.id].append(inputs[-1])
    return skip_graph


# ==========================================
# PREVIOUS UGP MODELS (PRESERVED INTACT)
# ==========================================

def combined_optimized_ws_graph(n, k, p, seed=None):
    if seed is not None:
        random.seed(seed)
    
    G = nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)
    in_degrees = {node: 0 for node in range(n)}
    for u, v in G.edges():
        in_degrees[max(u, v)] += 1
        
    for node in range(n):
        if in_degrees[node] > k:
            predecessors = [u for u in G.neighbors(node) if u < node]
            if len(predecessors) > k:
                predecessors_to_remove = random.sample(predecessors, len(predecessors) - k)
                for p_node in predecessors_to_remove:
                    G.remove_edge(p_node, node)
                    
                    candidates = [v for v in range(node + 1, n) if not G.has_edge(p_node, v)]
                    if candidates:
                        new_target = random.choice(candidates)
                        G.add_edge(p_node, new_target)
    
    if not nx.is_connected(G):
        G = nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)
    
    return G

def decaying_bounded_ws_graph(n, k, p, seed=None):
    if seed is not None:
        random.seed(seed)
    
    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    for j in range(1, k // 2 + 1):
        edges = [(i, (i + j) % n) for i in range(n)]
        G.add_edges_from(edges)
        
    for u, v in list(G.edges()):
        if random.random() < p:
            current_in_degrees = {node: 0 for node in range(n)}
            for edge_u, edge_v in G.edges():
                current_in_degrees[max(edge_u, edge_v)] += 1
            
            candidates = [node for node in range(n) if node != u and node != v and not G.has_edge(u, node)]
            valid_candidates = [node for node in candidates if current_in_degrees[node] < k + 2]
            
            if valid_candidates:
                G.remove_edge(u, v)
                new_v = random.choice(valid_candidates)
                G.add_edge(u, new_v)
                
    if not nx.is_connected(G):
        return nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)
    
    return G

def hub_preserving_ws_graph(n, k, p, seed=None):
    if seed is not None:
        random.seed(seed)
    
    G = nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)
    
    in_degrees = {node: 0 for node in range(n)}
    for u, v in G.edges():
        in_degrees[max(u, v)] += 1
        
    hub_threshold = int(k * 1.5)
    for node in range(n):
        if in_degrees[node] > hub_threshold:
            predecessors = [u for u in G.neighbors(node) if u < node]
            if len(predecessors) > hub_threshold:
                predecessors_to_remove = sorted(predecessors, reverse=True)[:len(predecessors) - hub_threshold]
                for p_node in predecessors_to_remove:
                    G.remove_edge(p_node, node)
                    
                    candidates = [v for v in range(node + 1, n) if not G.has_edge(p_node, v) and in_degrees.get(v, 0) < hub_threshold]
                    if candidates:
                        new_target = min(candidates) 
                        G.add_edge(p_node, new_target)
                        in_degrees[new_target] = in_degrees.get(new_target, 0) + 1
                        
    if not nx.is_connected(G):
        return nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)
        
    return G

def connected_bounded_ws_graph(n, k, p, seed=None):
    if seed is not None:
        random.seed(seed)
        
    max_in_degree = k + 1
    
    while True:
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for j in range(1, k // 2 + 1):
            edges = [(i, (i + j) % n) for i in range(n)]
            G.add_edges_from(edges)
            
        for u, v in list(G.edges()):
            if random.random() < p:
                current_in_degrees = {node: 0 for node in range(n)}
                for edge_u, edge_v in G.edges():
                    current_in_degrees[max(edge_u, edge_v)] += 1
                
                candidates = [node for node in range(n) if node != u and node != v and not G.has_edge(u, node)]
                valid_candidates = [node for node in candidates if current_in_degrees[node] < max_in_degree]
                
                if valid_candidates:
                    G.remove_edge(u, v)
                    new_v = random.choice(valid_candidates)
                    G.add_edge(u, new_v)
        
        if nx.is_connected(G):
            return G


# ==========================================
# UGP APPROACH 6: THE TWIN-GRAPH ASYMMETRY
# ==========================================

_twin_graph_call_counter = 0

def twin_graph_ws(n, k, seed=None):
    global _twin_graph_call_counter
    _twin_graph_call_counter += 1
    
    # Stage 1 (conv3): Preserve spatial edges, low rewiring probability
    if _twin_graph_call_counter % 2 == 1:
        return nx.connected_watts_strogatz_graph(n, k, p=0.20, tries=200, seed=seed)
    
    # Stage 2 (conv4): Maximize variance and super-highways, extreme rewiring
    else:
        return nx.connected_watts_strogatz_graph(n, k, p=0.90, tries=200, seed=(seed + 1 if seed else None))


# ==========================================
# UGP APPROACH 7: GREEDY PATH-LENGTH MINIMIZER
# ==========================================

def greedy_path_minimizer_graph(n, k, p, seed=None):
    if seed is not None:
        random.seed(seed)
        
    for _ in range(200): # Retry loop equivalent to standard WS
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for j in range(1, k // 2 + 1):
            edges = [(i, (i + j) % n) for i in range(n)]
            G.add_edges_from(edges)
            
        num_rewire = int(n * k * p / 2)
        edges_to_remove = list(G.edges())
        random.shuffle(edges_to_remove)
        
        rewired = 0
        for u, v in edges_to_remove:
            if rewired >= num_rewire:
                break
                
            G.remove_edge(u, v)
            if not nx.is_connected(G):
                G.add_edge(u, v)
                continue
                
            # Find shortest paths to all other nodes
            lengths = nx.single_source_shortest_path_length(G, u)
            
            # Identify valid candidates (not u, not currently connected)
            candidates = [node for node, length in lengths.items() if length > 1 and not G.has_edge(u, node)]
            
            if candidates:
                # GREEDY HACK: Force the edge to jump to the FURTHEST possible node
                target = max(candidates, key=lambda x: lengths[x])
                G.add_edge(u, target)
                rewired += 1
            else:
                G.add_edge(u, v)
                
        if nx.is_connected(G):
            return G
            
    # Fallback if the greedy algorithm pinches itself off completely
    return nx.connected_watts_strogatz_graph(n, k, p, tries=200, seed=seed)


def build_graph(Nodes, args):
    if args.graph_model == 'ER':
        return nx.random_graphs.erdos_renyi_graph(Nodes, args.P, args.graph_seed)
    elif args.graph_model == 'BA':
        return nx.random_graphs.barabasi_albert_graph(Nodes, args.M, args.graph_seed)
    elif args.graph_model in ['WS', 'Spatio-Temporal-WS']:
        return nx.random_graphs.connected_watts_strogatz_graph(Nodes, args.K, args.P, tries=200, seed=args.graph_seed)
    elif args.graph_model == 'Combined-Optimized-WS':
        return combined_optimized_ws_graph(Nodes, args.K, args.P, seed=args.graph_seed)
    elif args.graph_model == 'Decaying-Bounded-WS':
        return decaying_bounded_ws_graph(Nodes, args.K, args.P, seed=args.graph_seed)
    elif args.graph_model == 'Hub-Preserving-WS':
        return hub_preserving_ws_graph(Nodes, args.K, args.P, seed=args.graph_seed)
    elif args.graph_model == 'Connected-Bounded-WS':
        return connected_bounded_ws_graph(Nodes, args.K, args.P, seed=args.graph_seed)
    elif args.graph_model == 'Twin-Graph-WS':
        return twin_graph_ws(Nodes, args.K, seed=args.graph_seed)
    elif args.graph_model == 'Greedy-Path-WS':
        return greedy_path_minimizer_graph(Nodes, args.K, args.P, seed=args.graph_seed)
    else:
        # Default pure Hub WS (fallback for 'Pure-Hub-WS')
        return nx.connected_watts_strogatz_graph(Nodes, args.K, args.P, tries=200, seed=args.graph_seed)
