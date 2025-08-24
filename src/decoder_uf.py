from collections import defaultdict
from heapq import heappush, heappop

class Decoder_UF():
    def __init__(self, surface_code):
        self.measurement_nodes = surface_code.measurement_nodes
        self.boundary_nodes = surface_code.boundary_nodes
        self.edge_weights = surface_code.edge_weights

    def find(self, el):  
        if self.clusters[el][0] == 0:  
            self.clusters[el][0] = el
            return el
        while self.clusters[el][0] != el:
            el, self.clusters[el][0] = self.clusters[el][0], self.clusters[self.clusters[el][0]][0]
        return el
    
    def union(self, x, y): 
        if x == y:  
            return
        if self.clusters[x][1] < self.clusters[y][1]:
            x, y = y, x  
        self.clusters[y][0] = x  
        self.clusters[x][1] += self.clusters[y][1]  
        self.clusters[x][2] += self.clusters[y][2] 
        
    def find_node(self, graph, visited, tree, now_node):
        visited[now_node] = 1
        for neighbour in graph[now_node]:
            if not visited[neighbour]:
                tree.append((now_node, neighbour))
                tree, visited = self.find_node(graph, visited, tree, neighbour)
        return tree, visited

    def edge_line(self, erasure):
        graph, visited, tree = defaultdict(list), defaultdict(int), []
        for e1, e2 in erasure:
            graph[e1].append(e2)
            graph[e2].append(e1)
        for now_node in graph.keys():
            if not visited[now_node]:
                tree, visited = self.find_node(graph, visited, tree, now_node)
        return tree
    
    def grow(self, dim, root_now, stabilizer_type, reweight_edges):
        fusion_edges = []
        if reweight_edges == {}:
            for v in self.cluster_leaves[root_now]:
                now_neighbors = self.edge_weights[stabilizer_type][dim][v]
                for node in now_neighbors.keys():
                    cost = now_neighbors[node]
                    edge = (min(v, node), max(v, node))
                    if self.support_edges[edge] < 2:
                        self.support_edges[edge] = min(2, self.support_edges[edge] + cost)
                        if self.support_edges[edge] >= 2:
                            fusion_edges.append(edge)
        else:
            for edge in reweight_edges.keys():
                node_0, node_1 = edge[0], edge[1]
                if node_1 in self.edge_weights[stabilizer_type][dim][node_0].keys():
                    cost = self.edge_weights[stabilizer_type][dim][node_0][node_1]
                elif node_0 in self.edge_weights[stabilizer_type][dim][node_1].keys():
                    cost = self.edge_weights[stabilizer_type][dim][node_1][node_0]
                else:
                    continue
                self.support_edges[edge] = cost * 2
                if self.support_edges[edge] >= 2:
                    fusion_edges.append(edge)
        new_roots = defaultdict(int)
        found_roots = defaultdict(int)
        while fusion_edges: 
            u, v = fusion_edges.pop()
            u_root = self.find(u)
            v_root = self.find(v)
            if u_root != v_root:
                found_roots[u_root] += 1 
                found_roots[v_root] += 1
                if self.clusters[u_root][1] < self.clusters[v_root][1]:
                    u_root, v_root = v_root, u_root  # u have max cluster
                if len(self.cluster_leaves[v_root]) == 0: 
                    self.cluster_leaves[u_root].append(v_root) # v is single root
                else:
                    self.cluster_leaves[u_root].extend(self.cluster_leaves[v_root])
                self.union(u_root, v_root)
                if new_roots[v_root]:  # v not a new root
                    new_roots[v_root] = 0  
                if self.clusters[u_root][2] % 2 == 1:  # check parity
                    new_roots[u_root] += 1  
        for u in new_roots: # update leaves
            for v in self.cluster_leaves[u]: 
                now_neighbors = self.edge_weights[stabilizer_type][dim][v]
                for node in now_neighbors.keys():
                    edge = (min(v, node), max(v, node))
                    if not self.support_edges[edge] == 2:
                        break
                else:
                    if v not in self.boundary_nodes[stabilizer_type][dim]:
                        self.cluster_leaves[u].remove(v)
        if reweight_edges == {}:
            if not found_roots[root_now]:
                new_roots[root_now] += 1
        final_roots = [x for x in new_roots.keys() if new_roots[x]] 
        return final_roots
    
    def get_erasure(self, dim, syndromes, stabilizer_type, reweight_edges):
        self.clusters = defaultdict(lambda: [0, 1, 0])  # root_node, size, parity
        self.cluster_leaves = defaultdict(list)  # {root: [leaves]}
        self.support_edges = defaultdict(int) # {edges: weights}
        grow_order = []
        erasure = []
        for entry_num, syndrome in enumerate(syndromes):
            self.syndromes_dict[syndrome] = 1
            self.clusters[syndrome][0] = syndrome  # root_node
            self.clusters[syndrome][2] = 1  
            self.cluster_leaves[syndrome] = [syndrome]  
            heappush(grow_order, [1, entry_num+1, syndrome]) 
        entry_num = len(syndromes)
        reweight_num = 0
        while grow_order: 
            if reweight_num == 0:
                root_now = 0
            else:
                reweight_edges = {}
                grow_root = heappop(grow_order)
                root_now = grow_root[2]
                if self.clusters[root_now][0] != root_now:  # the current node is no longer the root node
                    continue
                if len(self.cluster_leaves[root_now]) != grow_root[0]: # the boundary is expanded
                    continue
                if root_now in self.boundary_nodes[stabilizer_type][dim]: 
                    continue
                sign_boundary = 0
                for leaf in self.cluster_leaves[root_now]:  # leaf nodes belong to boundary points
                    if leaf in self.boundary_nodes[stabilizer_type][dim]:
                        sign_boundary = 1
                        break
                if sign_boundary:
                    continue
                if self.clusters[root_now][2] % 2 == 0: 
                    continue
            new_odd_clusters = self.grow(dim, root_now, stabilizer_type, reweight_edges) 
            if len(new_odd_clusters) > 0:  
                for odd_clusters in new_odd_clusters:
                    heappush(grow_order, [len(self.cluster_leaves[odd_clusters]), entry_num, odd_clusters]) 
                    entry_num += 1
            reweight_num += 1
        for edge in self.support_edges.keys():
            if self.support_edges[edge] == 2:
                for u in edge:
                    if u in self.boundary_nodes[stabilizer_type][dim]:
                        now_root = self.find(u)
                        if self.clusters[now_root][2] %2 == 1:
                            self.clusters[now_root][2] -= 1
                            erasure.append(edge)
                        break
                else:
                    erasure.append(edge)
        return erasure
        
    def get_decoder_path(self, syndromes, stabilizer_type, reweight_edges = {}):
        if not syndromes:
            return []
        if len(syndromes[0]) == 2:
            dim = '2D'
        else:
            dim = '3D'
        re_path = []
        self.syndromes_dict = defaultdict(int)
        # erasure
        erasure = self.get_erasure(dim, syndromes, stabilizer_type, reweight_edges)
        # peeling
        edges = self.edge_line(erasure)

        vertex_count = defaultdict(int)
        for e0, e1 in edges:
            vertex_count[e0] += 1
            vertex_count[e1] += 1
            if e0 in self.boundary_nodes[stabilizer_type][dim]:
                self.syndromes_dict[e0] = 1
            if e1 in self.boundary_nodes[stabilizer_type][dim]:
                self.syndromes_dict[e1] = 1
        while edges:
            edge = edges.pop()
            if vertex_count[edge[0]] == 0:
                u, v = edge[0], edge[1]
            else:
                u, v = edge[1], edge[0]
            vertex_count[u] -= 1
            vertex_count[v] -= 1
            if self.syndromes_dict[u] == 1:
                re_path.append(edge)
                self.syndromes_dict[u] -= 1
                if self.syndromes_dict[v] == 1:
                    self.syndromes_dict[v] -= 1
                else:
                    self.syndromes_dict[v] += 1
        return re_path