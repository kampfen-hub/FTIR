from collections import defaultdict
import numpy as np

class latticeBuilderMixin:
    """
    Mixin class: Responsible for building the underlying lattice structure of different types of surface codes.

    Supports two lattice types: 'Surface-25' and 'Surface-13'.
    
    The lattice structure consists of four main components:
    - Data lattice: Positions of data qubits where quantum information is stored
    - Measurement lattice: Positions of stabilizer measurement qubits (Z and X type)
    - Boundary lattice: Edge positions for error chain termination (Z and X type)
    - Check lattice: Special measurement points for syndrome initialization (Z and X type)
    
    Coordinate system: Uses integer grid coordinates (x, y) for 2D positions
    """

    def build_lattice(self):
        """Initialize and construct the lattice based on the specified lattice type."""
        # Initialize lattice components
        self.data_lattice = []
        self.measurement_lattice = {'Z' : [], 'X' : []}
        self.boundary_lattice = {'Z' : [], 'X' : []}
        self.check_lattice = {'Z' : [], 'X' : []}
        
        # Build the appropriate lattice structure based on type
        if self.lattice_type == 'Surface-25':
            self._build_surface25()
        elif self.lattice_type == 'Surface-13':
            self._build_surface13()
        
    def _build_surface25(self):
        """Build the Surface-25 lattice structure."""
        self.data_lattice = []
        for x in range(self.len_lattice):
            # Data lattice
            self.data_lattice.extend((x, y) for y in range(x%2, self.len_lattice, 2))
            
            # Measurement lattice
            stabilizer_type = 'Z' if x % 2 == 0 else 'X'
            self.measurement_lattice[stabilizer_type].extend((x, y) for y in range((x + 1) % 2, self.len_lattice, 2))
            
            # Boundary lattice
            if x%2 == 0:
                self.boundary_lattice['Z'].extend([(x, -1), (x, self.len_lattice)])
                self.boundary_lattice['X'].extend([(-1, x), (self.len_lattice, x)])

            # Check lattice
            if x%2 == 0:
                self.check_lattice['Z'].append((x, 0)) 
                self.check_lattice['X'].append((0, x))
    
    def _build_surface13(self):
        """Build the Surface-13 lattice structure."""
        len_stabilizer = self.L - 1
        for x in range(self.len_lattice):
            start_y = min(abs(x + len_stabilizer), abs(x - len_stabilizer))
            end_y = self.len_lattice - start_y
            
            # Data lattice
            self.data_lattice.extend((x, y) for y in range(start_y, end_y, 2))
                
            # Measurement lattice
            if x <= len_stabilizer:
                dis = -2 * (x%2) + 1
            else:
                dis = -2 * ((x+1)%2) + 1

            stabilizer_type = 'Z' if x % 2 == 0 else 'X'
            self.measurement_lattice[stabilizer_type].extend((x, y) for y in range(start_y + dis, min(end_y + dis, self.len_lattice), 2))
            
            # Boundary lattice
            if x%2 == 0:
                if x < len_stabilizer:
                    self.boundary_lattice['Z'].append((x, start_y - 1))
                    self.boundary_lattice['X'].append((end_y, x))
                elif x == len_stabilizer:
                    self.boundary_lattice['Z'].extend([(x, end_y), (x, start_y - 1)])
                    self.boundary_lattice['X'].extend([(start_y - 1, x), (end_y, x)])
                else:
                    self.boundary_lattice['Z'].append((x, end_y))
                    self.boundary_lattice['X'].append((start_y - 1, x))

            # Check lattice
            if x < self.L:
                self.check_lattice['Z'].append((x, start_y))
                self.check_lattice['X'].append((x, end_y - 1))

class SpacetimeGridBuilderMixin:
    """
    Mixin class: Builds spacetime grid nodes and weights for quantum error correction codes.
    
    Functions include:
        - Generating boundary nodes and measurement nodes
        - Building 2D/3D adjacency relationships (i.e., spacetime graphs)
        - Calculating edge weights (based on error models)
    """

    def build_spacetime_grid(self):
        """Main method to build the spacetime grid structure including nodes and edge weights."""
        self.measurement_nodes = defaultdict(dict)
        self.boundary_nodes = defaultdict(dict)
        self.edge_weights = defaultdict(dict)
        
        self._cal_common_prob()
        for stabilizer_type in ['Z', 'X']:
            for dim in ['2D', '3D']:
                self.measurement_nodes[stabilizer_type][dim] = self._generate_measurement_nodes(stabilizer_type, dim)
                self.boundary_nodes[stabilizer_type][dim] = self._generate_boundary_nodes(stabilizer_type, dim)
                self.edge_weights[stabilizer_type][dim] = self._generate_edge_weights(stabilizer_type, dim)

    def _cal_common_prob(self):
        """
        Calculate common error probability components used in 3D weight calculations.
        
        These coefficients are derived from the error model in "Surface code quantum 
        computing with error rates over 1%" and represent different error pathways.
        """
        self.g1 = (4/15)*self.p
        self.g2 = (8/15)*self.p
        self.g3 = (2/3)*self.p
        self.g4 = self.p

    def _generate_measurement_nodes(self, stabilizer_type, dim):
        """
        Generate measurement nodes for the given stabilizer type and dimension.
        
        Args:
            stabilizer_type (str): Type of stabilizer ('Z' or 'X')
            dim (str): Dimension configuration ('2D' or '3D')
            
        Returns:
            list: List of node coordinates in the specified dimension
                - 2D: [(x, y), ...] - spatial coordinates only
                - 3D: [(x, y, t), ...] - spatial + time coordinates
        """
        measurement_lattice = self.measurement_lattice[stabilizer_type]
        if dim == '2D':
            return measurement_lattice
        elif dim == '3D':
            return [(node[0], node[1], t) for t in range(self.T) for node in measurement_lattice]
    
    def _generate_boundary_nodes(self, stabilizer_type, dim):
        """
        Generate boundary nodes for the given stabilizer type and dimension.
        
        Boundary nodes represent the termination points for error chains in the decoder.
        In 3D spacetime grid, boundary conditions include:
        - Temporal boundaries: spatial boundary nodes extended across time steps (0 to T-1)
        - Spatial boundaries: measurement nodes at final time slice (t = T)
        
        Args:
            stabilizer_type (str): Type of stabilizer ('Z' or 'X')
            dim (str): Dimension configuration ('2D' or '3D')
            
        Returns:
            list: List of boundary node coordinates with appropriate dimensionality
        """
        boundary_lattice = self.boundary_lattice[stabilizer_type]
        measurement_lattice = self.measurement_lattice[stabilizer_type]
        if dim == '2D':
            return boundary_lattice
        elif dim == '3D':
            boundary_nodes = [(node[0], node[1], t) for t in range(self.T) for node in boundary_lattice]
            boundary_nodes += [(node[0], node[1], self.T) for node in measurement_lattice]
            return boundary_nodes

    def _get_directions(self, stabilizer_type, dim):
        """
        Get possible connection directions for building adjacency relationships.
        
        Direction types represent different types of connections in the spacetime grid:
        - 'a': Time-like connections (temporal direction)
        - 'b': Spatial horizontal connections
        - 'd': Spatial vertical connections
        - 'c', 'e', 'f': Diagonal space-time connections
        
        Args:
            stabilizer_type (str): Type of stabilizer ('Z' or 'X')
            dim (str): Dimension configuration ('2D' or '3D')
            
        Returns:
            dict: Dictionary mapping direction types to coordinate offsets
        """
        if dim == '2D':
            return {
                'b': [[-2, 0], [2, 0]],
                'd': [[0, -2], [0, 2]]}
        if dim == '3D':
            if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
                return {
                    'a': [[0, 0, -1], [0, 0, 1]],
                    'b': [[-2, 0, 0], [2, 0, 0]],
                    'd': [[0, -2, 0], [0, 2, 0]],
                    'c': [[-2, 0, -1], [2, 0, 1]],
                    'e': [[0, -2, -1], [0, 2, 1]],
                    'f': [[2, -2, 1], [-2, 2, -1]]}
            else:
                return {
                    'a': [[0, 0, -1], [0, 0, 1]],
                    'b': [[-2, 0, 0], [2, 0, 0]],
                    'd': [[0, -2, 0], [0, 2, 0]],
                    'c': [[-2, 0, -1], [2, 0, 1]],
                    'e': [[0, 2, -1], [0, -2, 1]],
                    'f': [[2, 2, 1], [-2, -2, -1]]}
    

    def _generate_edge_weights(self, stabilizer_type, dim):
        """
        Generate edge weights between connected nodes in the spacetime grid.
        
        This method builds the adjacency graph by:
        1. Getting all possible connection directions
        2. For each measurement node, checking all possible connections
        3. Calculating weights for valid edges (connecting to measurement or boundary nodes)
        
        Args:
            stabilizer_type (str): Type of stabilizer ('Z' or 'X')
            dim (str): Dimension configuration ('2D' or '3D')
            
        Returns:
            dict: Nested dictionary of edge weights {source_node: {target_node: weight}}
        """
        edge_weights = defaultdict(lambda: defaultdict(dict))
        directions = self._get_directions(stabilizer_type, dim)
        measurement_nodes = self.measurement_nodes[stabilizer_type][dim]
        boundary_nodes = self.boundary_nodes[stabilizer_type][dim]
        valid_target_nodes = set(measurement_nodes + boundary_nodes)

        for current_node in measurement_nodes:
            for direction_type, direction_offsets in directions.items():
                for offset in direction_offsets:
                    target_node = tuple(a + b for a, b in zip(current_node, offset))
                    if target_node in valid_target_nodes:
                        weight = self._cal_weight(stabilizer_type, dim, direction_type, current_node, target_node)
                        if weight:
                            edge_weights[current_node][target_node] = weight
        return edge_weights

    def _cal_weight(self, stabilizer_type, dim, direct_type, current_node, target_node):
        """
        Calculate edge weights for quantum error correction decoders based on error models.
        
        This method computes the weight (error likelihood) for connections between nodes
        in the spacetime grid, converting raw error probabilities to decoder-appropriate formats.
        
        For 2D configurations:
        - MWPM decoder: Returns fixed weight of 2
        - UF decoder: Returns fixed weight of 1
        
        For 3D configurations:
        - Calculates detailed error probability using physical error model
        - Converts to log-likelihood ratio for MWPM (-log(probability))
        - Normalizes for UF decoder using confidence mapping
        
        Args:
            stabilizer_type (str): Type of stabilizer measurement ('Z' or 'X')
            dim (str): Spatial dimension configuration ('2D' or '3D')
            direct_type (str): Type of connection direction (a, b, c, d, e, f)
            current_node (tuple): Coordinates of source node (x, y) or (x, y, t)
            target_node (tuple): Coordinates of target node (x, y) or (x, y, t)
            
        Returns:
            float or int or False: Edge weight value
                - 2D MWPM: Integer weight of 2
                - 2D UF: Integer weight of 1
                - 3D valid: Calculated weight based on decoder type
                - Invalid edges: False (for zero/negative probabilities)
                
        Note:
            Weight calculation in 3D is based on detailed error models from:
            "Surface code quantum computing with error rates over 1%"
        """
        if dim == '2D':
            if self.decoder_type == 'MWPM':
                return 2
            elif self.decoder_type == 'UF':
                return 1
        if dim == '3D':
            weight = self._cal_weight_3d(stabilizer_type, dim, direct_type, current_node, target_node)
            if weight <= 0:
                return False
            else:
                if self.decoder_type == 'MWPM':
                    return round(-np.log(weight), 4)
                elif self.decoder_type == 'UF':
                    return self._cal_weight_3d_uf(weight)

    def _cal_weight_3d(self, stabilizer_type, dim, direct_type, node_0, node_1):
        # Surface code quantum computing with error rates over 1% : 1 - 23
        type_flip = {'X': 'Z', 'Z': 'X'}
        if direct_type in ['c', 'e', 'f']:
            if node_1 in self.boundary_nodes[stabilizer_type][dim] and node_1[2] != self.T:
                return 0
        
        weight = 0
        midnode = tuple(int((node_0[i] + node_1[i]) / 2) for i in range(3))

        if direct_type == 'a':
            weight += self.g4  # 21
            neighbors = [[-1, 0], [0, 1], [1, 0], [0, -1]]
            for neig in neighbors:
                if (midnode[0] + neig[0], midnode[1] + neig[1]) in self.data_lattice:
                    weight += self.g1  # 1 7 11 18

        elif direct_type == 'b':
            weight += (self.g1 + self.g3)  # 3 23
            if (node_1[0], node_1[1]) in self.measurement_lattice[stabilizer_type]:
                weight += self.g1  # 17

        elif direct_type == 'd':
            weight += (self.g1 + self.g3)  # 6 22
            if (node_1[0], node_1[1]) in self.measurement_lattice[stabilizer_type]:
                weight += self.g1  # 12
            if (midnode[0] + 1, midnode[1]) in self.measurement_lattice[type_flip[stabilizer_type]]:
                weight += self.g2  # 4
                if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
                    if (midnode[0] + 1, midnode[1] - 1) in self.data_lattice:
                        weight += self.g1  # 10
                else:
                    if (midnode[0] + 1, midnode[1] + 1) in self.data_lattice:
                        weight += self.g1
            if (midnode[0] - 1, midnode[1]) in self.measurement_lattice[type_flip[stabilizer_type]]:
                weight += self.g2  # 20
                if self.lattice_type == 'Surface-25' or stabilizer_type == 'Z':
                    if (midnode[0] - 1, midnode[1] + 1) in self.data_lattice:
                        weight += self.g1  # 10
                else:
                    if (midnode[0] - 1, midnode[1] - 1) in self.data_lattice:
                        weight += self.g1

        elif direct_type == 'c':
            weight += 2*self.g1  # 2 19
            if (midnode[0], midnode[1] - 1) in self.measurement_lattice[type_flip[stabilizer_type]]:
                weight += self.g1  # 16
            if (midnode[0], midnode[1] + 1) in self.measurement_lattice[type_flip[stabilizer_type]]:
                weight += self.g1  # 8

        elif direct_type == 'e': 
            weight += 2*self.g1  # 5 13

        elif direct_type == 'f':
            if (midnode[0], midnode[1]) not in self.measurement_lattice[type_flip[stabilizer_type]]:
                return weight
            if (midnode[0], midnode[1] - 1) in self.data_lattice:
                weight += self.g1  # 9
            if (midnode[0], midnode[1] + 1) in self.data_lattice:
                weight += self.g1  # 15

        return weight
    
    def _cal_weight_3d_uf(self, weight):
        """
        Calculate normalized weights specifically for Union-Find decoder.
        
        This method normalizes calculated error probabilities to discrete confidence
        levels suitable for the Union-Find decoding algorithm. The normalization
        maps continuous probability values to discrete weight categories based on
        a reference error probability.
        
        Args:
            weight (float): Raw calculated error probability from _cal_weight_3d()
            
        Returns:
            float: Normalized weight value (1.0, 0.8, or 0.6) for Union-Find decoder
            
        Note:
            The normalization uses -log(2*g1 + g3) as reference probability,
            where g1 and g3 are single and three-qubit error components.
        """
        # TODO： Adjust weight calculation method for UF decoder
        # weight_uf_line = [1, 1, 1, 0.7, 0.7, 0.7]
        normalized_weight = -np.log(2 * self.g1 + self.g3) / -np.log(weight)
        if normalized_weight >= 1:
            return 1
        elif normalized_weight >= 2/3:
            return 0.8
        else:
            return 0.6

class SurfaceCode(latticeBuilderMixin, SpacetimeGridBuilderMixin):
    """
    Surface Code quantum error correction implementation with configurable lattice types.
    
    This class implements a comprehensive surface code decoder that supports multiple
    lattice configurations and decoding algorithms. It combines lattice structure 
    building capabilities with spacetime grid construction for 2D and 3D decoding.
    
    Supported Features:
    - Multiple lattice types: 'Surface-25' and 'Surface-13' 
    - Configurable code distance (L) and time steps (T)
    - Two decoding algorithms: Minimum Weight Perfect Matching (MWPM) and Union-Find (UF)
    - 2D and 3D spacetime grid support
    - Detailed error modeling based on physical error rates
    
    The class follows a mixin architecture where:
    - latticeBuilderMixin: Handles underlying lattice structure construction
    - SpacetimeGridBuilderMixin: Manages spacetime grid and weight calculations
    
    Typical Usage:
        # Create surface code instance
        sc = SurfaceCode(L=3, T=5, p=0.01, decoder_type='MWPM', lattice_type='Surface-25')
        
        # Generate blank lattice for operations
        lattice = sc.blank_lattice()
        
        # Access constructed lattices and grids
        measurement_nodes = sc.measurement_nodes
        edge_weights = sc.edge_weights
    
    Attributes:
        L (int): Surface code distance (defines code strength)
        T (int): Number of syndrome measurement rounds (time steps)
        p (float): Physical error rate (0.0 to 1.0)
        len_lattice (int): Lattice dimension (2*L-1)
        decoder_type (str): Decoding algorithm ('MWPM' or 'UF')
        lattice_type (str): Lattice configuration ('Surface-25' or 'Surface-13')
        error_dict (list): Pauli error combination lookup table
    """

    def __init__(self, L, T, p, decoder_type = 'MWPM', lattice_type = 'Surface-25'):
        """
        Initialize SurfaceCode with specified parameters.
        
        Args:
            L (int): Surface code distance (must be positive integer)
            T (int): Number of time steps for syndrome measurements (must be positive)
            p (float): Physical error rate (0.0 to 1.0)
            decoder_type (str): Decoding algorithm ('MWPM' or 'UF'), default 'MWPM'
            lattice_type (str): Lattice configuration ('Surface-25' or 'Surface-13'), default 'Surface-25'
        """
        self.L = L 
        self.T = T 
        self.p = p 
        
        self.len_lattice = 2 * L - 1 
        self.decoder_type = decoder_type    
        self.lattice_type = lattice_type   
        # Pauli error combination mapping: result of (i ⊕ j) operation
        # Index mapping: 0=I, 1=X, 2=Z, 3=Y
        self.error_dict = [[0,1,2,3],[1,0,3,2],[2,3,0,1],[3,2,1,0]]

        self.build_lattice() 
        self.build_spacetime_grid()

    def blank_lattice(self):
        """
        Create a blank lattice array for surface code operations.
        
        Returns:
            numpy.ndarray: Zero-initialized 2D array matching lattice dimensions
        """
        return np.zeros((self.len_lattice, self.len_lattice))