/**
 * Guard: every string-literal error code used by server call sites must be
 * registered, because `normalizeErrorCode` turns any other string into
 * SERVER_INTERNAL_ERROR while the HTTP status stays as passed.
 *
 * Scans the source text of src/server (no route modules are imported) for
 *   - createError(message, status, 'CODE')
 *   - new ApiError({ ..., code: 'CODE', ... })
 * and requires each CODE to be a value of ErrorCodes, a key of
 * LegacyCodeMapping, or in the owner allow-list below.
 *
 * ERROR_CODES_GUARD_ROOT overrides the scanned directory (used to prove the
 * guard fails when a made-up code appears in a copy of a route file).
 */

import * as fs from 'fs';
import * as path from 'path';
import {
  ErrorCodes,
  ErrorCodeToStatus,
  LegacyCodeMapping,
  normalizeErrorCode,
} from '../../src/server/errors/errorCodes';

/**
 * Codes that call sites use but no registered code fits. They are left for the
 * owner to decide; until then they surface as SERVER_INTERNAL_ERROR.
 */
const OWNER_ALLOW_LIST: readonly string[] = [
  // 409 from game.ts history append: no registered "history conflict" code.
  'HISTORY_CONFLICT',
  // 413 request body too large (game.ts, rulesUxTelemetry.ts): no 413 code is registered.
  'PAYLOAD_TOO_LARGE',
  // 409 from leaveGameRoute.ts when the game status changed under the request: nothing fits.
  'GAME_STATUS_CHANGED',
  // 500 from createGameRoute.ts: SERVER_INTERNAL_ERROR is already the right code.
  'INVITE_CODE_GENERATION_FAILED',
];

const SERVER_ROOT = process.env.ERROR_CODES_GUARD_ROOT
  ? path.resolve(process.env.ERROR_CODES_GUARD_ROOT)
  : path.resolve(__dirname, '../../src/server');

interface CodeSite {
  file: string;
  code: string;
}

/** Replace comments with spaces (keeps offsets); string/template contents are kept. */
function blankComments(src: string): string {
  let out = '';
  let i = 0;
  while (i < src.length) {
    const c = src[i];
    const n = src[i + 1];
    if (c === '/' && n === '/') {
      while (i < src.length && src[i] !== '\n') {
        out += ' ';
        i++;
      }
    } else if (c === '/' && n === '*') {
      const end = src.indexOf('*/', i + 2);
      const stop = end === -1 ? src.length : end + 2;
      out += src.slice(i, stop).replace(/[^\n]/g, ' ');
      i = stop;
    } else if (c === "'" || c === '"') {
      let j = i + 1;
      while (j < src.length && src[j] !== c && src[j] !== '\n') j += src[j] === '\\' ? 2 : 1;
      out += src.slice(i, j + 1);
      i = j + 1;
    } else if (c === '`') {
      let j = i + 1;
      let depth = 0;
      while (j < src.length && !(src[j] === '`' && depth === 0)) {
        if (src[j] === '\\') j++;
        else if (src[j] === '$' && src[j + 1] === '{') {
          depth++;
          j++;
        } else if (src[j] === '}' && depth > 0) depth--;
        j++;
      }
      out += src.slice(i, j + 1);
      i = j + 1;
    } else {
      out += c;
      i++;
    }
  }
  return out;
}

/** Split the text between an opening bracket and its match into top-level comma segments. */
function topLevelSegments(src: string, openIdx: number): string[] {
  const segments: string[] = [];
  let depth = 0;
  let start = openIdx + 1;
  let i = openIdx;
  while (i < src.length) {
    const c = src[i];
    if (c === "'" || c === '"') {
      i++;
      while (i < src.length && src[i] !== c) i += src[i] === '\\' ? 2 : 1;
    } else if (c === '`') {
      i++;
      let tdepth = 0;
      while (i < src.length && !(src[i] === '`' && tdepth === 0)) {
        if (src[i] === '\\') i++;
        else if (src[i] === '$' && src[i + 1] === '{') {
          tdepth++;
          i++;
        } else if (src[i] === '}' && tdepth > 0) tdepth--;
        i++;
      }
    } else if (c === '(' || c === '{' || c === '[') {
      depth++;
    } else if (c === ')' || c === '}' || c === ']') {
      depth--;
      if (depth === 0) {
        segments.push(src.slice(start, i));
        return segments;
      }
    } else if (c === ',' && depth === 1) {
      segments.push(src.slice(start, i));
      start = i + 1;
    }
    i++;
  }
  return segments;
}

const STRING_LITERAL = /^(['"])([^'"\\]*)\1$/;

function extractLiteralCodes(source: string): string[] {
  const src = blankComments(source);
  const codes: string[] = [];

  for (const m of src.matchAll(/\bcreateError\s*\(/g)) {
    const open = (m.index ?? 0) + m[0].length - 1;
    const third = topLevelSegments(src, open)[2];
    const lit = third === undefined ? null : STRING_LITERAL.exec(third.trim());
    if (lit) codes.push(lit[2]);
  }

  for (const m of src.matchAll(/\bnew\s+ApiError\s*\(\s*\{/g)) {
    const open = (m.index ?? 0) + m[0].length - 1;
    for (const field of topLevelSegments(src, open)) {
      const kv = /^\s*code\s*:\s*(.*)$/s.exec(field);
      const lit = kv ? STRING_LITERAL.exec(kv[1].trim()) : null;
      if (lit) codes.push(lit[2]);
    }
  }
  return codes;
}

function listTsFiles(dir: string): string[] {
  const files: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) files.push(...listTsFiles(full));
    else if (entry.isFile() && entry.name.endsWith('.ts')) files.push(full);
  }
  return files;
}

function collectSites(root: string): CodeSite[] {
  return listTsFiles(root).flatMap((file) =>
    extractLiteralCodes(fs.readFileSync(file, 'utf8')).map((code) => ({
      file: path.relative(root, file),
      code,
    }))
  );
}

const registeredValues = new Set<string>(Object.values(ErrorCodes));
const legacyKeys = new Set<string>(Object.keys(LegacyCodeMapping));
const isHandled = (code: string): boolean =>
  registeredValues.has(code) || legacyKeys.has(code) || OWNER_ALLOW_LIST.includes(code);

describe('unregistered error codes guard', () => {
  const sites = collectSites(SERVER_ROOT);

  it('finds a plausible number of literal call sites (guards against a broken extractor)', () => {
    expect(sites.length).toBeGreaterThanOrEqual(100);
  });

  it('every literal code is registered, legacy-mapped or on the owner allow-list', () => {
    const unknown = sites
      .filter((s) => !isHandled(s.code))
      .map((s) => `${s.file}: ${s.code}`)
      .sort();
    expect(unknown).toEqual([]);
  });

  it('the allow-list holds exactly the four owner strings, all still used and unmapped', () => {
    expect([...OWNER_ALLOW_LIST].sort()).toEqual([
      'GAME_STATUS_CHANGED',
      'HISTORY_CONFLICT',
      'INVITE_CODE_GENERATION_FAILED',
      'PAYLOAD_TOO_LARGE',
    ]);
    const used = new Set(sites.map((s) => s.code));
    for (const code of OWNER_ALLOW_LIST) {
      expect(registeredValues.has(code)).toBe(false);
      expect(legacyKeys.has(code)).toBe(false);
      expect(used.has(code)).toBe(true);
    }
  });

  it('the extractor sees multi-line createError calls and ApiError code fields', () => {
    const sample = [
      "// createError('x', 400, 'IN_A_COMMENT');",
      'throw createError(',
      '  `template, with (parens) and ${a(1, 2)}`,',
      '  400,',
      "  'MADE_UP_CODE_ONE'",
      ');',
      "throw new ApiError({ message: 'm', code: 'MADE_UP_CODE_TWO', details: { code: 'NESTED' } });",
      'throw createError(msg, 400, someVariable);',
    ].join('\n');
    expect(extractLiteralCodes(sample)).toEqual(['MADE_UP_CODE_ONE', 'MADE_UP_CODE_TWO']);
  });
});

describe('LegacyCodeMapping', () => {
  it('maps every legacy key to a registered ErrorCodes value', () => {
    for (const [legacy, target] of Object.entries(LegacyCodeMapping)) {
      expect({ legacy, registered: registeredValues.has(target) }).toEqual({
        legacy,
        registered: true,
      });
    }
  });

  const addedMappings: Array<[string, string]> = [
    ['NOT_AUTHENTICATED', ErrorCodes.AUTH_REQUIRED],
    ['INSUFFICIENT_PERMISSIONS', ErrorCodes.AUTH_FORBIDDEN],
    ['TOKEN_VERIFICATION_FAILED', ErrorCodes.AUTH_TOKEN_INVALID],
    ['REFRESH_TOKEN_VERIFICATION_FAILED', ErrorCodes.AUTH_REFRESH_TOKEN_INVALID],
    ['VALIDATION_ERROR', ErrorCodes.VALIDATION_FAILED],
    ['INVALID_USER_ID', ErrorCodes.VALIDATION_INVALID_ID],
    ['INVALID_STATUS_PARAMETER', ErrorCodes.VALIDATION_INVALID_QUERY_PARAMS],
    ['INVALID_FIXTURE', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_TIMEOUT', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_RULES_OPTIONS', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_RULES_UX_EVENT_TYPE', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_RULES_UX_BOARD_TYPE', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_RULES_UX_NUM_PLAYERS', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_DIFFICULTY_CALIBRATION_EVENT_TYPE', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_DIFFICULTY_CALIBRATION_BOARD_TYPE', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_DIFFICULTY_CALIBRATION_NUM_PLAYERS', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_DIFFICULTY_CALIBRATION_DIFFICULTY', ErrorCodes.VALIDATION_INVALID_REQUEST],
    ['INVALID_DIFFICULTY_CALIBRATION_OPT_IN', ErrorCodes.VALIDATION_INVALID_REQUEST],
  ];

  it.each(addedMappings)('normalizes %s to %s', (legacy, target) => {
    expect(normalizeErrorCode(legacy)).toBe(target);
  });

  it('keeps the statuses the call sites pass compatible with the mapped codes', () => {
    // Call sites pass 401 (auth), 403 (permissions) and 400 (validation).
    expect(ErrorCodeToStatus[ErrorCodes.AUTH_REQUIRED]).toBe(401);
    expect(ErrorCodeToStatus[ErrorCodes.AUTH_TOKEN_INVALID]).toBe(401);
    expect(ErrorCodeToStatus[ErrorCodes.AUTH_REFRESH_TOKEN_INVALID]).toBe(401);
    expect(ErrorCodeToStatus[ErrorCodes.AUTH_FORBIDDEN]).toBe(403);
    for (const code of [
      ErrorCodes.VALIDATION_FAILED,
      ErrorCodes.VALIDATION_INVALID_ID,
      ErrorCodes.VALIDATION_INVALID_QUERY_PARAMS,
      ErrorCodes.VALIDATION_INVALID_REQUEST,
    ]) {
      expect(ErrorCodeToStatus[code]).toBe(400);
    }
  });

  it('leaves the owner strings unmapped', () => {
    for (const code of OWNER_ALLOW_LIST) {
      expect(normalizeErrorCode(code)).toBe(ErrorCodes.SERVER_INTERNAL_ERROR);
    }
  });
});
