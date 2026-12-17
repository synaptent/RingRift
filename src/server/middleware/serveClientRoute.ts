import express, { type RequestHandler } from 'express';
import { nonPagePaths } from '../../shared/utils/spaNavigation';

// A client route such as /puzzles can also be a directory of data files.
// Let the navigation handler serve those routes at the requested URL.
export function serveClientAssets(root: string): RequestHandler {
  return express.static(root, { redirect: false });
}

/** Serve a fixed filename relative to the build root. Express otherwise
 * applies its dotfile policy even to a hidden ancestor of the checkout. */
export function serveClientRoute(root: string): RequestHandler {
  return (req, res, next) => {
    if (!req.accepts('html') || nonPagePaths.some((pattern) => pattern.test(req.path))) {
      return next();
    }
    res.sendFile('index.html', { root });
  };
}
