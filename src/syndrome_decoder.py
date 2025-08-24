from edge_reweighter import EdgeReweighterMixin
from decoder_mwpm import Decoder_MWPM
from decoder_uf import Decoder_UF
from correction_verifier import CorrectionVerifier
from copy import deepcopy

class SyndromeDecoder(EdgeReweighterMixin):
    """
    Orchestrates the quantum error correction decoding process for surface codes.
    
    This class integrates error generation, decoding algorithms (like MWPM), 
    correction application, and verification. It supports both simple decoding
    and iterative reweighting strategies to improve decoding performance.
    
    The decoding process typically involves:
    1. Using syndromes to find paths (e.g., via MWPM).
    2. Converting paths into data qubit corrections.
    3. Applying corrections to the original error state.
    4. (Optionally) Iteratively refining the process using reweighting.
    5. Verifying the final correction result.
    """

    def __init__(self, surface_code, error_generator, reweight_sign = 0):
        self.decoder_type = surface_code.decoder_type
        self.lattice_type = surface_code.lattice_type
        self.measurement_lattice = surface_code.measurement_lattice
        self.check_lattice = surface_code.check_lattice
        self.blank_lattice = surface_code.blank_lattice
        self.add_error = error_generator.add_error
        self.reweight_sign = reweight_sign
        if self.decoder_type == 'MWPM':
            self.decoder = Decoder_MWPM(surface_code)
        elif self.decoder_type == 'UF':
            self.decoder = Decoder_UF(surface_code)
        self.correction_verifier = CorrectionVerifier(surface_code)

    def decoding(self, lattice, T, dim, p):
        """
        Runs the complete decoding simulation pipeline.

        This method combines error simulation, syndrome extraction, and decoding
        to produce a corrected lattice state.

        Args:
            initial_lattice (numpy.ndarray): The initial state of data qubit errors.
            num_rounds (int): The number of syndrome measurement rounds (T).
            dimension (str): The simulation dimension ('2D' or '3D').
            error_rate (float): The physical error rate (p).

        Returns:
            numpy.ndarray: The final lattice state after applying corrections.
        """
        syndromes_line = self.get_syndromes_line(lattice, T, dim, p)
        lattice = self.decode_syndromes(lattice, syndromes_line)
        return lattice
    
    def get_syndromes_line(self, lattice, T, dim, p):
        """
        Simulates error cycles and extracts syndrome measurements.

        This method performs multiple rounds of error generation and stabilizer
        measurement. It compares consecutive stabilizer measurements to identify
        changes (syndromes) which indicate the presence of errors.

        Args:
            initial_lattice (numpy.ndarray): The initial state of data qubit errors.
            num_rounds (int): The number of syndrome measurement rounds (T).
            dimension (str): The simulation dimension ('2D' or '3D').
            error_rate (float): The physical error rate (p).

        Returns:
            dict: A dictionary containing lists of syndrome locations.
                  Keys: 'Z', 'X'. Values: list of (x, y, t) tuples.
        """
        if dim not in ['2D', '3D']:
            raise ValueError(f"Dimension must be '2D' or '3D', got {dim}")
        
        syndromes_line = {'Z' : [], 'X' : []}
        stabilizer = self.blank_lattice()
        for t in range(T):
            lattice, stabilizer_measure = self.add_error(lattice, dim, p)
            syndromes = (stabilizer + stabilizer_measure) % 2
            for stabilizer_type in ['Z', 'X']:
                for x, y in self.measurement_lattice[stabilizer_type]:
                    if syndromes[x, y] == 1:
                        if dim == '2D':
                            node = (x, y)
                        elif dim == '3D':
                            node = (x, y, t)
                        syndromes_line[stabilizer_type].append(node)
            stabilizer = stabilizer_measure.copy()
        return syndromes_line

    def decode_syndromes(self, lattice, syndromes_line):
        """
        Main entry point for the decoding process.
        
        Selects between simple decoding and iterative decoding based on the
        `reweight_sign` configuration.
        """
        if not self.reweight_sign:
            return self._simple_decoding(lattice, syndromes_line)
        else:
            return self._iterative_decoding(lattice, syndromes_line)

    def _simple_decoding(self, lattice, syndromes_line):
        """
        Performs a single-round, independent decoding for X and Z errors.
        
        This method decodes X errors using Z-type syndromes and Z errors 
        using X-type syndromes, independently of each other.
        
        Process:
        1. Decode X corrections using Z syndromes.
        2. Decode Z corrections using X syndromes.
        3. Apply both sets of corrections to the lattice.
        
        Args:
            lattice (numpy.ndarray): The lattice containing original data qubit errors.
            syndromes_line (dict): Syndrome measurements ('Z' and 'X').
            
        Returns:
            numpy.ndarray: Final error state lattice after corrections.
        """
        x_path = self.decoder.get_decoder_path(syndromes_line['Z'], 'Z')  # 'Z' indicates Z-syndrome-derived path
        x_corr = self.correction_verifier.correction_path(x_path, 'Z')
        z_path = self.decoder.get_decoder_path(syndromes_line['X'], 'X')  # 'X' indicates X-syndrome-derived path
        z_corr = self.correction_verifier.correction_path(z_path, 'X')
        return self.correction_verifier.correction_lattice(lattice, x_corr, z_corr)
    
    def _iterative_decoding(self, lattice, syndromes_line, max_reweight = 10):
        """
        Performs iterative decoding with edge reweighting to improve results.
        
        This method alternates between decoding X and Z errors. After decoding
        one type, it reweights edges based on the path found and uses these
        weights for the next decoding step of the other type. This process
        continues until a stable correction is found or a maximum number of
        iterations is reached.
        
        The goal is to find a pair of X and Z corrections that are mutually
        consistent and lead to a valid final state.
        
        Args:
            lattice (numpy.ndarray): The lattice containing original data qubit errors.
            syndromes_line (dict): Syndrome measurements ('Z' and 'X').
            max_reweight (int, optional): Maximum number of reweighting iterations.
                                          Defaults to 10.
            
        Returns:
            numpy.ndarray: Final error state lattice after iterative corrections.
        """
        x_history, z_history= [], []
        # X
        x_path = self.decoder.get_decoder_path(syndromes_line['Z'], 'Z')
        x_corr = self.correction_verifier.correction_path(x_path, 'Z')
        
        # Z
        z_reweight_edges = self.edge_reweight(x_path, 'Z')
        z_path = self.decoder.get_decoder_path(syndromes_line['X'], 'X', z_reweight_edges)
        z_corr = self.correction_verifier.correction_path(z_path, 'X')

        x_corr_per = deepcopy(x_corr)
        x_history.append(x_corr_per)
        
        # X
        x_reweight_edges = self.edge_reweight(z_path, 'X')
        x_path = self.decoder.get_decoder_path(syndromes_line['Z'], 'Z', x_reweight_edges)
        x_corr = self.correction_verifier.correction_path(x_path, 'Z')
        
        iteration_count = 0
        while not self.correction_verifier.correction_duplicate_check(x_history, x_corr) and iteration_count <= max_reweight:
            iteration_count += 1
            z_corr_per = deepcopy(z_corr)
            z_history.append(z_corr_per)
            
            # Z
            z_reweight_edges = self.edge_reweight(x_path, 'Z')
            z_path = self.decoder.get_decoder_path(syndromes_line['X'], 'X', z_reweight_edges)
            z_corr = self.correction_verifier.correction_path(z_path, 'X')
            
            x_corr_per = deepcopy(x_corr)
            x_history.append(x_corr_per)
            
            if not self.correction_verifier.correction_duplicate_check(z_history, z_corr):
                iteration_count += 1
                # X
                x_reweight_edges = self.edge_reweight(z_path, 'X')
                x_path = self.decoder.get_decoder_path(syndromes_line['Z'], 'Z', x_reweight_edges)
                x_corr = self.correction_verifier.correction_path(x_path, 'Z')
        return self.correction_verifier.correction_lattice(lattice, x_corr, z_corr)

    def decode_result_check(self, corr_grid):
        """
        Checks if the final correction result is logically valid.
        
        A valid correction should result in no logical errors. This is checked
        by verifying that the "check operators" (logical operators) yield a
        trivial outcome (+1 eigenvalue) when applied to the corrected state.
        """
        self.decode_validity_check(corr_grid)
        check_line = {'Z':[], 'X':[]}
        check_label = {'Z':[1, 3], 'X':[2, 3]}
        for error_type in ['Z', 'X']:
            for j in self.check_lattice[error_type]:
                if corr_grid[j[0], j[1]] in check_label[error_type]:
                    check_line[error_type].append(1)
        if sum(check_line['Z']) % 2 == 1 or sum(check_line['X']) % 2 == 1:
            return True
        return False
    
    def decode_validity_check(self, grid_check):
        """
        Verifies that a given error configuration is a valid correction.
        
        This check ensures that applying the correction `grid_check` to a 
        perfect (blank) state does not introduce any syndromes. In other words,
        `grid_check` itself should represent a set of errors that can be 
        corrected without leaving any residual syndrome.
        
        This is done by simulating the error generation process with zero
        physical error rate (`p=0`) but using the `grid_check` as the initial
        state. If any syndromes are generated, it means `grid_check` is not
        a valid standalone correction configuration.
        """
        _, stabilizer_measure = self.add_error(grid_check, '2D', 0)
        if stabilizer_measure.sum() != 0:
            raise ValueError('Correction is not valid.')
