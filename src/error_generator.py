import random as rd
import numpy as np

class ErrorGenerator:
    """
    Quantum error generator for surface code simulations with realistic error models.
    
    This class implements a comprehensive error generation framework for surface code
    quantum error correction simulations. It applies physically motivated error models
    that reflect real quantum hardware behavior including:
    
    Error Types:
    - Single qubit Pauli errors (X, Z, Y) on data qubits
    - Error propagation from data qubits to stabilizer measurements
    - Measurement errors on stabilizer readouts
    
    The error generation follows the standard surface code error model where:
    1. Data qubits experience independent Pauli errors with probability p
    2. Errors propagate to adjacent stabilizer measurements based on syndrome extraction
    3. Stabilizer measurements have imperfect readout fidelity
    """

    def __init__(self, surface_code):
        self.lattice_type = surface_code.lattice_type
        self.error_dict = surface_code.error_dict
        self.data_lattice = surface_code.data_lattice
        self.measurement_lattice = surface_code.measurement_lattice
        # Initialize stabilizer interaction direction vectors
        self._init_directions()
    
    def _init_directions(self):
        """
        Initialize stabilizer interaction direction vectors based on lattice type.
        
        Direction vectors define how stabilizer measurements interact with
        neighboring data qubits during syndrome extraction. The vectors point
        from stabilizer positions to adjacent data qubit positions.
        """
        if self.lattice_type == 'Surface-25':
            self.directions = {'Z' : [(-1,0), (0,-1), (0,1), (1,0)], 'X' : [(-1,0), (0,-1), (0,1), (1,0)]}
        elif self.lattice_type == 'Surface-13':
            self.directions = {'Z' : [(-1,0), (0,-1), (0,1), (1,0)], 'X' : [(-1,0), (0,1), (0,-1), (1,0)]}

    def add_error(self, lattice, dim, p):
        """
        Generate complete error configuration by applying physical error model.
 
        Args:
            initial_lattice (numpy.ndarray): Starting lattice configuration (usually blank)
            dim (str): Spatial dimension ('2D' or '3D')
            p (float): Physical error probability per qubit/measurement
            
        Returns:
            tuple: (data_qubit_errors, stabilizer_measurements)
                - data_qubit_errors: Lattice with applied Pauli errors (0=I, 1=X, 2=Z, 3=Y)
                - stabilizer_measurements: Syndrome measurements with readout errors
        """
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"Error probability must be between 0.0 and 1.0, got {p}")
        if dim not in ['2D', '3D']:
            raise ValueError(f"Dimension must be '2D' or '3D', got {dim}")

        lattice = self.error_single(lattice, p)
        stabilizer = self.error_cont(lattice, dim, p)
        stabilizer_measure = self.error_measurement(stabilizer, dim, p)
        return lattice, stabilizer_measure
    
    def error_single(self, lattice, p):
        """
        Apply single qubit Pauli errors to data qubits with given probability.
        
        This method implements independent single-qubit error generation where
        each data qubit experiences a Pauli error (X, Y, or Z) with probability p.
        """
        for x, y in self.data_lattice:
            if rd.random() < p: 
                lattice[x,y] = self.error_dict[int(lattice[x, y])][rd.randint(1,3)]
        return lattice

    def error_cont(self, lattice, dim, p):
        """
        Propagate data qubit errors to stabilizer measurements through CNOT interactions.
        
        This method implements the error propagation step in surface code syndrome extraction,
        where data qubit errors are transferred to stabilizer measurement qubits via CNOT gates.
        The propagation follows the stabilizer measurement circuit where each stabilizer
        interacts with 4 neighboring data qubits in sequence.
        """
        stabilizer = np.zeros_like(lattice)
        for cnot_direction_index in range(4):  # Four sequential CNOT operations
            for stabilizer_type in ['Z', 'X']:
                for stabilizer_x, stabilizer_y in self.measurement_lattice[stabilizer_type]:
                    direction_x, direction_y = self.directions[stabilizer_type][cnot_direction_index]
                    data_x, data_y = stabilizer_x + direction_x, stabilizer_y + direction_y
                    if (data_x, data_y) in self.data_lattice:
                        # Get current states of stabilizer and data qubit errors
                        current_stabilizer_error = int(stabilizer[stabilizer_x, stabilizer_y])
                        current_data_error = int(lattice[data_x, data_y])
                        if stabilizer_type == 'Z': 
                            if current_data_error in [1, 3]:  
                                stabilizer[stabilizer_x, stabilizer_y] = self.error_dict[current_stabilizer_error][1]
                            if current_stabilizer_error in [2, 3]:  
                                lattice[data_x, data_y] = self.error_dict[current_data_error][2]
                        else:  
                            if current_data_error in [2, 3]:  
                                stabilizer[stabilizer_x, stabilizer_y] = self.error_dict[current_stabilizer_error][2]
                            if current_stabilizer_error in [1, 3]:  
                                lattice[data_x, data_y] = self.error_dict[current_data_error][1]
                        
                        # Apply additional CNOT gate errors in 3D mode
                        if dim == '3D' and rd.random() < p:
                            # Generate random CNOT error type (1-15 representing 15 error combinations)
                            cnot_error_type = rd.randint(1,15)
                            # Decompose 15-error type into stabilizer and data qubit error components
                            # Each CNOT error can affect both stabilizer and data qubit
                            stabilizer_error_component = cnot_error_type // 4
                            data_error_component = cnot_error_type % 4
                            stabilizer[stabilizer_x, stabilizer_y] = self.error_dict[int(stabilizer[stabilizer_x, stabilizer_y])][stabilizer_error_component]
                            lattice[data_x, data_y] = self.error_dict[int(lattice[data_x, data_y])][data_error_component]
        return stabilizer

    def error_measurement(self, stabilizer, dim, p): 
        """
        Apply measurement errors to stabilizer readouts with given probability.
        
        This method simulates imperfect stabilizer measurement fidelity by applying
        measurement errors to the propagated syndrome results. Measurement errors
        cause correct syndrome outcomes to be flipped, modeling realistic quantum
        hardware limitations.
        """
        stabilizer_measure = np.zeros_like(stabilizer)
        for stabilizer_type in ['Z', 'X']:
            for stabilizer_x, stabilizer_y in self.measurement_lattice[stabilizer_type]:
                current_stabilizer_error = int(stabilizer[stabilizer_x, stabilizer_y])
                if stabilizer_type == 'Z':  
                    if current_stabilizer_error in [1, 3]:
                        stabilizer_measure[stabilizer_x, stabilizer_y] = 1
                else:  
                    if current_stabilizer_error in [2, 3]:
                        stabilizer_measure[stabilizer_x, stabilizer_y] = 1
                if dim == '3D' and rd.random() < p:
                    stabilizer_measure[stabilizer_x, stabilizer_y] = (stabilizer_measure[stabilizer_x, stabilizer_y] + 1) % 2
        return stabilizer_measure