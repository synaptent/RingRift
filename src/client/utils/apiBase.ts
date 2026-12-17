import { readEnv } from '../../shared/utils/envFlags';
import { getClientEnv } from './clientEnv';

/** VITE_API_URL is the complete HTTP base including any deployment prefix. */
export function configuredApiBase(): string | undefined {
  const configured = (getClientEnv().VITE_API_URL ?? readEnv('VITE_API_URL'))?.trim();
  return configured ? configured.replace(/\/+$/, '') : undefined;
}

/** Public fetch calls default to the same relative path used by Vite's proxy. */
export function apiPath(path: `/${string}`): string {
  return (configuredApiBase() ?? '/api') + path;
}
