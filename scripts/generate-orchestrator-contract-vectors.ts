/** Compatibility entry point for the two-cell territory and payment sequence. */
import { runGenerator } from './contractVectorBundles';
import { twoCellPair } from './generate-territory-contract-vectors';

if (require.main === module) runGenerator(() => ({ territory_processing: twoCellPair() }));
