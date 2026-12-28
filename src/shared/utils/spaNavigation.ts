/** Express and the installed service worker should serve index.html for
 * client routes only. The worker may include the query string in the URL.
 * Keep dotted user IDs valid under /player and /game. */
export const nonPagePaths = [
  /^[^?]*\/\./,
  /^\/(?:api|socket\.io|metrics|healthz?|readyz?|assets|scenarios)(?:[/?]|$)/i,
  // One extensionless puzzle ID is a page. Never return HTML for a missing bank.
  /^\/puzzles\/(?![\w-]+\/?(?:\?|$))[^?]+/i,
  /^\/[^/?]+\.[^/?]+(?:\?|$)/,
];
