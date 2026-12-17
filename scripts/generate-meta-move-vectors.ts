/** One canonical opening for both the focused and extended R180 generators. */
import { runGenerator } from './contractVectorBundles';
import { buildMetaMoveVectors } from './generate-extended-contract-vectors';

if (require.main === module) runGenerator(() => ({ meta_moves: buildMetaMoveVectors() }));
