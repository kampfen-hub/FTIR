from collections import defaultdict
import numpy as np

class EdgeReweighterMixin:
    """
    Mixin class for reweighting edges in a spacetime graph based on a decoding path.
    """
    
    def add_weight(self, reweight_edges, re_node_0, re_node_1, weight):
        reweight_edges[(min(re_node_0, re_node_1), max(re_node_0, re_node_1))] += weight

    def edge_reweight(self, decoding_path, stabilizer_type):
        reweight_edges = defaultdict(float)
        if decoding_path == []:
            return reweight_edges
        if len(decoding_path[0][0]) == 2:
            self._edge_reweight_2d(reweight_edges, decoding_path)
        else:
            self._edge_reweight_3d(reweight_edges, decoding_path, stabilizer_type)

        for edge, weight in reweight_edges.items():
            if self.decoder_type == 'MWPM':
                if len(edge[0]) == 3:
                    weight = weight*(3/5)
                reweight_edges[edge] = round(-np.log(weight), 4)

        return reweight_edges
    
    def _edge_reweight_2d(self, reweight_edges, decoding_path):
        for node0, node1 in decoding_path:
            mid_node = [int( (node0[i] + node1[i]) / 2) for i in range(2)]
            if node0[0] == node1[0]:
                re_node_0, re_node_1 = (mid_node[0]-1, mid_node[1]), (mid_node[0]+1, mid_node[1])
            else:
                re_node_0, re_node_1 = (mid_node[0], mid_node[1]-1), (mid_node[0], mid_node[1]+1)
            self.add_weight(reweight_edges, re_node_0, re_node_1, 0.999)

    def _edge_reweight_3d(self, reweight_edges, decoding_path, stabilizer_type):
        for node0, node1 in decoding_path:
            mid_node = [int( (node0[i] + node1[i]) / 2) for i in range(2)]
            # a
            if node0[0] == node1[0] and node0[1] == node1[1]:
                self._edge_reweight_3d_a(reweight_edges, node0, node1, mid_node, stabilizer_type)
            # b
            elif node0[1] == node1[1] and node0[2] == node1[2]:
                self._edge_reweight_3d_b(reweight_edges, node0, node1, mid_node, stabilizer_type)
            # d
            elif node0[0] == node1[0] and node0[2] == node1[2]:
                self._edge_reweight_3d_d(reweight_edges, node0, node1, mid_node, stabilizer_type)
            # c
            elif node0[1] == node1[1]: 
                self._edge_reweight_3d_c(reweight_edges, node0, node1, mid_node, stabilizer_type)
            # e 
            elif node0[0] == node1[0]:
                self._edge_reweight_3d_e(reweight_edges, node0, node1, mid_node, stabilizer_type)
            # f
            else:
                self._edge_reweight_3d_f(reweight_edges, node0, node1, mid_node, stabilizer_type)

    def _edge_reweight_3d_a(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # f1
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]+1, node0[2]), (mid_node[0]+1, mid_node[1]-1, node1[2])
        else:
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-1, node0[2]), (mid_node[0]+1, mid_node[1]+1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 2/31)
        if self.decoder_type == 'UF':
            return
        # c1 c2
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-1, node0[2]), (mid_node[0]+1, mid_node[1]-1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/31)
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]+1, node0[2]), (mid_node[0]+1, mid_node[1]+1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/31)
        # d1 d2
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-1, node0[2]), (mid_node[0]-1, mid_node[1]+1, node0[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 3/31)
        re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1]-1, node1[2]), (mid_node[0]+1, mid_node[1]+1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 3/31)

    def _edge_reweight_3d_b(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # d1
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-1, node0[2]), (mid_node[0], mid_node[1]+1, node0[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/2)

    def _edge_reweight_3d_d(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # b1
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1], node0[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 3/14)
        if self.decoder_type == 'UF':
            return
        # a1 a2
        re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/14)
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]-1, mid_node[1], node0[2]-1)
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/14)
        # c1 c2
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]-1), (mid_node[0]+1, mid_node[1], node0[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/14)
        re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/14)
        # d1 d2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1]-2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/21)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]-1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/21)
        else:
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1]+2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/21)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]-1, mid_node[1]-2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/21)
        # e1 e2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1]-2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]-1), (mid_node[0]-1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
        else:
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1]+2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]-1), (mid_node[0]-1, mid_node[1]-2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
        # f1 f2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]+2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]-1), (mid_node[0]+1, mid_node[1]-2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
        else:
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-2, node0[2]), (mid_node[0]+1, mid_node[1], node0[2]+1)
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]-1), (mid_node[0]+1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/42)

    def _edge_reweight_3d_c(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # e1
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-1, node0[2]), (mid_node[0], mid_node[1]+1, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        else:
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]+1, node0[2]), (mid_node[0], mid_node[1]-1, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        # a1 a2
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-1, node0[2]), (mid_node[0], mid_node[1]-1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/16)
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1]+1, node0[2]), (mid_node[0], mid_node[1]+1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/16)
        # d1 d2
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-1, node0[2]), (mid_node[0], mid_node[1]+1, node0[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 3/16)
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-1, node1[2]), (mid_node[0], mid_node[1]+1, node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 3/16)

    def _edge_reweight_3d_e(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # c1
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1], node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/4)
        else:
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node1[2]), (mid_node[0]+1, mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/4)
        if self.decoder_type == 'UF':
            return
        # d1 d2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]-1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1], node1[2]), (mid_node[0]+1, mid_node[1]-2, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        else:
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-2, node1[2]), (mid_node[0]-1, mid_node[1], node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0]+1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        # f1 f2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node0[2]), (mid_node[0]+1, mid_node[1]-2, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]+2, node0[2]), (mid_node[0]+1, mid_node[1], node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        else:
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1]-2, node1[2]), (mid_node[0]+1, mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0]-1, mid_node[1], node1[2]), (mid_node[0]+1, mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)

    def _edge_reweight_3d_f(self, reweight_edges, node0, node1, mid_node, stabilizer_type):
        # a1
        re_node_0, re_node_1 =  (mid_node[0], mid_node[1], node0[2]), (mid_node[0], mid_node[1], node1[2])
        self.add_weight(reweight_edges, re_node_0, re_node_1, 1/4)
        if self.decoder_type == 'UF':
            return
        # d1 d2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-2, node0[2]), (mid_node[0], mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1], node1[2]), (mid_node[0], mid_node[1]+2, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        else:
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-2, node1[2]), (mid_node[0], mid_node[1], node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1], node0[2]), (mid_node[0], mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        # e1 e2
        if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-2, node0[2]), (mid_node[0], mid_node[1], node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1], node0[2]), (mid_node[0], mid_node[1]+2, node1[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        else:
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1]-2, node1[2]), (mid_node[0], mid_node[1], node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
            re_node_0, re_node_1 =  (mid_node[0], mid_node[1], node1[2]), (mid_node[0], mid_node[1]+2, node0[2])
            self.add_weight(reweight_edges, re_node_0, re_node_1, 1/8)
        