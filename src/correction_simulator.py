from surface_code import SurfaceCode
from error_generator import ErrorGenerator
from syndrome_decoder import SyndromeDecoder

class QuantumErrorCorrectionSimulator:
    """
    Simulates quantum error correction using surface codes.
    
    This class orchestrates the full simulation loop: 
    error generation, syndrome extraction, decoding, correction application, 
    and logical error checking for evaluating logical error rates.
    """
    # TODO decoder_type = 'UF' waiting for optimization
    # TODO lattice_type = 'Surface-13' not verified yet
    def __init__(self, L, T, p, reweight_sign = 0, decoder_type = 'MWPM', lattice_type = 'Surface-25', simulate_dim = '3D'):
        self.L = L
        self.T = T
        self.p = p
        self.surface_code = SurfaceCode(L=L, T=T, p=p, decoder_type = decoder_type, lattice_type = lattice_type)
        self.error_generator = ErrorGenerator(self.surface_code)
        self.syndrome_decoder = SyndromeDecoder(self.surface_code, self.error_generator, reweight_sign = reweight_sign)

        self.decoder_type = decoder_type
        self.reweight_sign = reweight_sign
        self.simulate_dim = simulate_dim
        self.check_T = 1
        self.check_dim = '2D'
        self.check_p = 0

    def run_simulate(self, max_iters = 10000000, max_errors = 50000, interval_errors = 64):
        iter_num, error_num = 0, 0
        lattice_state = self.surface_code.blank_lattice()
        while iter_num < max_iters and error_num < max_errors:
            # Simulate errors, extract syndromes, decode, and apply corrections
            lattice_state = self.syndrome_decoder.decoding(lattice_state, self.T, self.simulate_dim, self.p)
            # Decoding results are mapped to 2D verification
            lattice_check = self.syndrome_decoder.decoding(lattice_state, self.check_T, self.check_dim, self.check_p)
            # Check the correctness of the decoding results
            sign_error = self.syndrome_decoder.decode_result_check(lattice_check)

            iter_num += 1
            if sign_error:
                error_num += 1
                # Decoding error, initializing lattice
                lattice_state = self.surface_code.blank_lattice()

                if error_num % interval_errors == 0:
                    error_rate = round(error_num / ((iter_num-error_num) * self.T), 6)
                    print(f'L={self.L}, T={self.T}, p={self.p}, {self.decoder_type}, reweight={self.reweight_sign}, error_num={error_num}, iter_num={iter_num}, error_rate={error_rate}')