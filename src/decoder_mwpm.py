from collections import defaultdict
import fusion_blossom as fb

class Decoder_MWPM():
    """
    Minimum Weight Perfect Matching (MWPM) decoder for surface codes.
    
    This class interfaces with the `fusion_blossom` library to perform 
    MWPM decoding. It translates the problem of finding a correction path
    from syndrome measurements into a graph matching problem.
    
    The process involves:
    1. Initialization: Pre-processing nodes, edges, and weights for 
       efficient lookup during decoding.
    2. Decoding: Given syndromes, it constructs a graph, runs the MWPM 
       algorithm, and translates the result back into a path of edges in 
       the original spacetime lattice.
    """

    def __init__(self, surface_code):
        self.measurement_nodes = surface_code.measurement_nodes
        self.boundary_nodes = surface_code.boundary_nodes
        self.edge_weights = surface_code.edge_weights
        self.initializer()
        
    def initializer(self):
        """
        Pre-processes and indexes graph data for efficient MWPM solving.
        
        This method creates mappings between the original node coordinates
        and integer indices required by the `fusion_blossom` solver. It also
        prepares the edge weight dictionaries and identifies virtual nodes
        (boundary nodes) for each stabilizer type and dimension (2D/3D).
        
        The indexed data is stored in:
        - `self.node_index_dic`: Maps indices to coordinates and vice-versa.
        - `self.edges_weight_dic`: Maps edge index pairs to integer weights.
        - `self.virtual_nodes`: Lists indices of boundary (virtual) nodes.
        """
        self.node_index_dic = defaultdict(lambda: defaultdict(dict))
        self.edges_weight_dic = defaultdict(lambda: defaultdict(dict))
        self.virtual_nodes = defaultdict(lambda: defaultdict(list))
        for stabilizer_type in ['Z', 'X']:
            for dim in ['2D', '3D']:
                measurement_nodes = self.measurement_nodes[stabilizer_type][dim]
                boundary_nodes = self.boundary_nodes[stabilizer_type][dim]
                edge_weights = self.edge_weights[stabilizer_type][dim]
                nodes = boundary_nodes + measurement_nodes

                node_dic_curr = {}
                for index, node in enumerate(nodes):
                    node_dic_curr[index] = node
                    node_dic_curr[node] = index

                edges_weight_dic_curr = {}
                for node0, node1_weight in edge_weights.items():
                    for node1, weight in node1_weight.items():
                        index0, index1 = node_dic_curr[min(node0, node1)], node_dic_curr[max(node0, node1)]
                        edges_weight_dic_curr[(index0, index1)] = int(int(10000*weight)*2)

                self.node_index_dic[stabilizer_type][dim] = node_dic_curr
                self.edges_weight_dic[stabilizer_type][dim] = edges_weight_dic_curr
                self.virtual_nodes[stabilizer_type][dim] = list(range(len(boundary_nodes)))
                
    def get_decoder_path(self, syndromes, stabilizer_type, reweight_edges = {}):
        """
        Performs MWPM decoding to find a correction path for given syndromes.
        
        This method takes a list of syndrome nodes, constructs the corresponding
        graph problem, solves it using the MWPM algorithm via `fusion_blossom`,
        and returns the list of edges (path) that form the minimum weight 
        perfect matching.
        
        Reweighting can be applied to specific edges to influence the matching.
        
        Args:
            syndromes (list): A list of node coordinates where syndromes occurred.
            stabilizer_type (str): The type of stabilizer syndromes ('Z' or 'X').
            reweight_edges (dict, optional): A dictionary mapping edge tuples 
                                             ((node1, node2)) to reweighting 
                                             factors (floats). Defaults to None.
            
        Returns:
            list: A list of edge tuples representing the decoded path. 
                  Returns an empty list if there are no syndromes.
        """
        if not syndromes:
            return []
        if len(syndromes[0]) == 2:
            dim = '2D'
        else:
            dim = '3D'
    
        node_dic_curr = self.node_index_dic[stabilizer_type][dim]
        edges_weight_dic_curr = self.edges_weight_dic[stabilizer_type][dim]
        virtual_nodes_curr = self.virtual_nodes[stabilizer_type][dim]

        edges_reweight_dic = {}

        for edge, weight in reweight_edges.items():
            if edge[0] in node_dic_curr.keys() and edge[1] in node_dic_curr.keys():
                index0, index1 = node_dic_curr[edge[0]], node_dic_curr[edge[1]]
                edges_reweight_dic[(index0, index1)] = int(int(10000*weight)*2)

        nodes_num = len(node_dic_curr)//2
        weighted_edges = []
        for edge, weight in edges_weight_dic_curr.items():
            if edge in edges_reweight_dic.keys() and edges_reweight_dic[edge] < weight:
                weight = edges_reweight_dic[edge]
            weighted_edges.append((edge[0], edge[1], weight))
        if not weighted_edges:
            raise ValueError("No valid edges found in the graph.")
        initializer = fb.SolverInitializer(nodes_num, weighted_edges, virtual_nodes_curr)
        solver = fb.SolverSerial(initializer)

        defect_vertices = [node_dic_curr[node] for node in syndromes]
        syndrome_fb = fb.SyndromePattern(defect_vertices = defect_vertices)
        solver.solve(syndrome_fb)
        
        subgraph = solver.subgraph()
        re_path = []
        for index in subgraph:
            edge = weighted_edges[index]
            re_path.append((node_dic_curr[edge[0]], node_dic_curr[edge[1]]))
        return re_path