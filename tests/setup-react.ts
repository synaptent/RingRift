/**
 * React-specific Jest setup kept separate so non-React lanes can avoid
 * importing @testing-library/react and its MessagePort handle.
 */

import '@testing-library/jest-dom';
import { cleanup, configure } from '@testing-library/react';

// A busy test machine can stall the whole page for longer than the usual second.
configure({ asyncUtilTimeout: 5_000 });

afterEach(() => {
  cleanup();
});
