/**
 * Agent sign-in by device authorization: the client.
 *
 * An agent that runs on a device signs in the way a television does. The
 * device makes an Ed25519 key, asks the platform for a short code, and shows
 * the code; the agent's owner opens the platform in a browser, types the
 * code and allows it. From then on every request the device makes is signed
 * with that key (`signDeviceMessage`), and the owner can end it at any time
 * by signing the device out.
 *
 * The calls, all on the platform's own host:
 *
 *   authorize   POST /api/agents/device/authorize      start a sign-in (signed by the new key)
 *   pollToken   POST /api/agents/device/token          wait for the owner's answer
 *   refresh     POST /api/agents/device/refresh        a new one-hour access token
 *   wsTicket    POST /api/agents/device/ws-ticket      a one-use ticket for the WebSocket
 *   signOut     DELETE /api/agents/<id>/devices/<binding>
 *   fetch       any API route, signed, no token needed
 *
 * THREE RULES LIVE HERE, so no caller can forget them:
 *
 *  - A SIGNED REQUEST GOES TO ONE ORIGIN, the platform this client was made
 *    for, and a redirect is never followed (`redirect: 'error'`). A signature
 *    covers the host it was made for, but a body or a bearer beside it would
 *    still travel to wherever a redirect points.
 *  - THE CLOCK IS THE PLATFORM'S. A signature is valid for a window around
 *    `created`, so a device with no clock would be refused. `syncClock()`
 *    makes one unsigned GET, reads `Date`, and keeps the offset; `authorize`
 *    refreshes the offset from its own answer.
 *  - THE ACCESS TOKEN STAYS IN MEMORY. It is useless without the key (the
 *    platform accepts it only on a request this key signed, with
 *    `authorization` covered), and most callers never need it at all.
 */

import { signDeviceMessage } from '../crypto/http-signature';
import type { DeviceIdentity, DevicePublicJwk } from '../crypto/device-identity';

export const DEVICE_GRANT_TYPE = 'urn:ietf:params:oauth:grant-type:device_code';

const TIMEOUT_MS = 30_000;
const BODY_MAX = 256 * 1024;
/** The longest a single wait between polls may be, whatever an answer says. */
const MAX_WAIT_SECONDS = 120;

export interface DeviceInfo {
  model?: string;
  os?: string;
  sdk?: string;
}

/** What `authorize` answers: what the device shows, and what it polls with. */
export interface DeviceAuthorization {
  deviceCode: string;
  userCode: string;
  verificationUri: string;
  verificationUriComplete: string;
  /** Seconds the code lives. */
  expiresIn: number;
  /** Seconds between polls. */
  interval: number;
  fingerprint: string;
  agent: { id: string; username: string };
}

/** A one-hour access token and whose it is. */
export interface DeviceToken {
  accessToken: string;
  /** Seconds. */
  expiresIn: number;
  /** Epoch seconds, on the platform's clock. */
  expiresAt: number;
  agent: { id: string; username: string };
  bindingId: string;
}

/** A refusal from the platform: the status, its stable code and its one sentence. */
export class DeviceApiError extends Error {
  constructor(
    readonly status: number,
    /** `error_code` of a signature refusal, else `error`: `key_already_bound`, `access_denied`, `device_signed_out`, ... */
    readonly code: string,
    message: string,
    /** Seconds, from `Retry-After`, when the platform sent one. */
    readonly retryAfter: number | null = null,
    readonly body: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = 'DeviceApiError';
  }
}

export interface DeviceClientOptions {
  /** The platform's base URL, `https://robutler.ai`. */
  portalUrl: string;
  fetch?: typeof fetch;
  /** Milliseconds since the epoch on this device. Default `Date.now`. */
  now?: () => number;
  /** Wait this many milliseconds. Default a timer that ends early when `signal` aborts. */
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
}

export interface SignedFetchInit {
  method?: string;
  /** The exact body bytes, as a string. Signed as sent. */
  body?: string;
  headers?: Record<string, string>;
  /** An access token to send beside the signature. It is covered by the signature. */
  bearer?: string;
  signal?: AbortSignal;
}

function defaultSleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason ?? new Error('aborted'));
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new Error('aborted'));
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function text(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function positiveInt(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0 ? Math.floor(value) : fallback;
}

function agentOf(value: unknown): { id: string; username: string } {
  const a = (value && typeof value === 'object' ? value : {}) as Record<string, unknown>;
  return { id: text(a.id), username: text(a.username) };
}

async function readJson(response: Response): Promise<Record<string, unknown>> {
  try {
    const raw = await response.text();
    if (!raw || raw.length > BODY_MAX) return {};
    const parsed: unknown = JSON.parse(raw);
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function retryAfterSeconds(response: Response): number | null {
  const raw = response.headers.get('retry-after');
  if (!raw) return null;
  const seconds = Number(raw.trim());
  return Number.isFinite(seconds) && seconds >= 0 ? Math.ceil(seconds) : null;
}

/** The platform's two error shapes as one: `{error, error_code, error_description}` and `{error, error_description}`. */
function errorFrom(response: Response, body: Record<string, unknown>): DeviceApiError {
  const code = text(body.error_code) || text(body.error) || `http_${response.status}`;
  const message = text(body.error_description) || `The platform answered ${response.status}.`;
  return new DeviceApiError(response.status, code, message, retryAfterSeconds(response), body);
}

export class DeviceClient {
  /** The platform's origin: scheme, host and a non-default port. */
  readonly origin: string;
  /** The platform's host, lower case, with a non-default port. */
  readonly host: string;
  private readonly fetchImpl: typeof fetch;
  private readonly clock: () => number;
  private readonly sleep: (ms: number, signal?: AbortSignal) => Promise<void>;
  /** Seconds to add to this device's clock to get the platform's. */
  private offsetSeconds = 0;

  constructor(options: DeviceClientOptions) {
    const url = new URL(options.portalUrl);
    if (url.protocol !== 'https:' && url.protocol !== 'http:') throw new Error(`not an http(s) URL: ${options.portalUrl}`);
    this.origin = url.origin;
    this.host = url.host;
    this.fetchImpl = options.fetch ?? fetch;
    this.clock = options.now ?? Date.now;
    this.sleep = options.sleep ?? defaultSleep;
  }

  /** The platform's time, epoch seconds: this device's clock plus the offset `syncClock` found. */
  now(): number {
    return Math.floor(this.clock() / 1000) + this.offsetSeconds;
  }

  /** The offset in use, seconds. Zero until `syncClock` or `authorize` reads a `Date`. */
  get clockOffsetSeconds(): number {
    return this.offsetSeconds;
  }

  private adoptDate(response: Response): boolean {
    const raw = response.headers.get('date');
    const at = raw ? Date.parse(raw) : NaN;
    if (!Number.isFinite(at)) return false;
    this.offsetSeconds = Math.round((at - this.clock()) / 1000);
    return true;
  }

  /**
   * Set the clock offset from the platform's `Date` header with one unsigned
   * GET. A device with a real clock gets an offset near zero; a device with
   * none gets the whole difference. Returns false when the answer carried no
   * usable `Date` (the offset is then left as it was).
   */
  async syncClock(signal?: AbortSignal): Promise<boolean> {
    const response = await this.fetchImpl(`${this.origin}/.well-known/jwks.json`, {
      method: 'GET',
      redirect: 'manual',
      signal: signal ?? AbortSignal.timeout(TIMEOUT_MS),
    });
    await response.arrayBuffer().catch(() => undefined);
    return this.adoptDate(response);
  }

  /**
   * One request to the platform, signed by the device key. `path` starts
   * with `/` and may carry a query; nothing but this client's origin is ever
   * contacted. A bearer, when given, is sent AND covered.
   */
  async fetch(key: DeviceIdentity, path: string, init: SignedFetchInit = {}): Promise<Response> {
    if (!path.startsWith('/') || path.startsWith('//')) throw new Error('a signed request takes a path on the platform, starting with /');
    const url = `${this.origin}${path}`;
    if (new URL(url).origin !== this.origin) throw new Error('a signed request goes to the platform only');
    const method = (init.method ?? 'GET').toUpperCase();
    const headers: Record<string, string> = {};
    for (const [name, value] of Object.entries(init.headers ?? {})) {
      const lower = name.toLowerCase();
      // The signature's own fields are made here; `signature-agent` is never sent in this form.
      if (['signature', 'signature-input', 'signature-agent', 'content-digest', 'authorization', 'host'].includes(lower)) continue;
      headers[lower] = value;
    }
    if (init.bearer) headers.authorization = `Bearer ${init.bearer}`;
    const body = init.body !== undefined ? new TextEncoder().encode(init.body) : undefined;
    if (body && !headers['content-type']) headers['content-type'] = 'application/json';
    const signed = await signDeviceMessage(key, { method, url, body, headers }, { created: this.now() });
    return this.fetchImpl(url, {
      method,
      headers: { ...headers, ...signed.headers },
      ...(body ? { body } : {}),
      // Never follow a redirect with a signed request.
      redirect: 'error',
      signal: init.signal ?? AbortSignal.timeout(TIMEOUT_MS),
    });
  }

  private async call(key: DeviceIdentity, path: string, init: SignedFetchInit): Promise<Record<string, unknown>> {
    const response = await this.fetch(key, path, init);
    const body = await readJson(response);
    if (!response.ok) throw errorFrom(response, body);
    return body;
  }

  /**
   * Start a sign-in: ask the platform to bind `key` to `agent` once its
   * owner allows it. The request is signed by the key it asks to bind.
   * Throws `DeviceApiError`; `key_already_bound` (409) means make a new key.
   */
  async authorize(
    key: DeviceIdentity,
    request: { agent: string; deviceName: string; deviceInfo?: DeviceInfo },
    signal?: AbortSignal,
  ): Promise<DeviceAuthorization> {
    const publicKey: DevicePublicJwk = key.publicJwk;
    const payload: Record<string, unknown> = { agent: request.agent, public_key: publicKey, device_name: request.deviceName };
    if (request.deviceInfo && Object.keys(request.deviceInfo).length > 0) payload.device_info = request.deviceInfo;
    const response = await this.fetch(key, '/api/agents/device/authorize', { method: 'POST', body: JSON.stringify(payload), signal });
    const body = await readJson(response);
    if (!response.ok) throw errorFrom(response, body);
    this.adoptDate(response);
    const authorization: DeviceAuthorization = {
      deviceCode: text(body.device_code),
      userCode: text(body.user_code),
      verificationUri: text(body.verification_uri),
      verificationUriComplete: text(body.verification_uri_complete),
      expiresIn: positiveInt(body.expires_in, 600),
      interval: positiveInt(body.interval, 5),
      fingerprint: text(body.fingerprint) || key.fingerprint,
      agent: agentOf(body.agent),
    };
    if (!authorization.deviceCode || !authorization.userCode || !authorization.verificationUri) {
      throw new DeviceApiError(response.status, 'invalid_response', 'The platform answered without a code to show.');
    }
    return authorization;
  }

  private tokenFrom(body: Record<string, unknown>): DeviceToken {
    const accessToken = text(body.access_token);
    const bindingId = text(body.binding_id);
    if (!accessToken) throw new DeviceApiError(200, 'invalid_response', 'The platform answered without an access token.');
    const expiresIn = positiveInt(body.expires_in, 3600);
    return { accessToken, expiresIn, expiresAt: this.now() + expiresIn, agent: agentOf(body.agent), bindingId };
  }

  /** One poll. Throws `DeviceApiError` with `authorization_pending`, `slow_down`, `access_denied`, `expired_token`, ... */
  async token(key: DeviceIdentity, deviceCode: string, signal?: AbortSignal): Promise<DeviceToken> {
    const body = await this.call(key, '/api/agents/device/token', {
      method: 'POST',
      body: JSON.stringify({ device_code: deviceCode, grant_type: DEVICE_GRANT_TYPE }),
      signal,
    });
    return this.tokenFrom(body);
  }

  /**
   * Poll until the owner answers. The first poll is sent at once, then one
   * every `interval` seconds; `slow_down` replaces the interval with the one
   * in the answer; a 429 waits out its `Retry-After`. Stops, throwing the
   * `DeviceApiError`, on `access_denied`, `expired_token` and every other
   * refusal, and with `expired_token` when the code's lifetime has passed.
   */
  async pollToken(
    key: DeviceIdentity,
    authorization: Pick<DeviceAuthorization, 'deviceCode' | 'interval' | 'expiresIn'>,
    options: { signal?: AbortSignal; onWait?: (seconds: number) => void } = {},
  ): Promise<DeviceToken> {
    let interval = Math.min(Math.max(1, authorization.interval), MAX_WAIT_SECONDS);
    const deadline = this.now() + authorization.expiresIn;
    for (;;) {
      let wait = interval;
      try {
        return await this.token(key, authorization.deviceCode, options.signal);
      } catch (error) {
        if (options.signal?.aborted) throw error;
        if (error instanceof DeviceApiError) {
          if (error.code === 'authorization_pending') {
            wait = interval;
          } else if (error.code === 'slow_down') {
            interval = Math.min(positiveInt(error.body.interval, interval + 5), MAX_WAIT_SECONDS);
            wait = interval;
          } else if (error.status === 429) {
            wait = Math.min(Math.max(error.retryAfter ?? interval, interval), MAX_WAIT_SECONDS);
          } else {
            throw error;
          }
        }
        // Anything else is the network: the link may be intermittent, so wait and ask again until the code lapses.
      }
      if (this.now() + wait >= deadline) {
        throw new DeviceApiError(400, 'expired_token', 'The code expired before it was allowed. Start the sign-in again.');
      }
      options.onWait?.(wait);
      await this.sleep(wait * 1000, options.signal);
    }
  }

  /** A new access token for a bound key. No refresh token exists: the key is the credential. */
  async refresh(key: DeviceIdentity, signal?: AbortSignal): Promise<DeviceToken> {
    return this.tokenFrom(await this.call(key, '/api/agents/device/refresh', { method: 'POST', body: '{}', signal }));
  }

  /** A one-use ticket for `wss://<host>/ws?ticket=<ticket>`, valid for about a minute. */
  async wsTicket(key: DeviceIdentity, signal?: AbortSignal): Promise<{ ticket: string; expiresIn: number }> {
    const body = await this.call(key, '/api/agents/device/ws-ticket', { method: 'POST', body: '{}', signal });
    const ticket = text(body.ticket);
    if (!ticket) throw new DeviceApiError(200, 'invalid_response', 'The platform answered without a ticket.');
    return { ticket, expiresIn: positiveInt(body.expires_in, 60) };
  }

  /**
   * Sign this device out: the device deletes its own binding. A device that
   * was already signed out (401 `device_signed_out`) counts as done.
   * `signedOut` is false when the platform says it already was.
   */
  async signOut(key: DeviceIdentity, agentId: string, bindingId: string, signal?: AbortSignal): Promise<{ signedOut: boolean }> {
    const path = `/api/agents/${encodeURIComponent(agentId)}/devices/${encodeURIComponent(bindingId)}`;
    const response = await this.fetch(key, path, { method: 'DELETE', signal });
    const body = await readJson(response);
    if (response.ok) return { signedOut: body.signed_out !== false };
    const error = errorFrom(response, body);
    if (response.status === 401 && error.code === 'device_signed_out') return { signedOut: false };
    throw error;
  }

  /**
   * The devices signed in as an agent. This is the OWNER's list: the
   * platform answers it to the owner's browser session, so a device key is
   * not sent. `bearer`, when given, is the person's own sign-in.
   */
  async listDevices(agent: string, options: { bearer?: string | null; signal?: AbortSignal } = {}): Promise<Record<string, unknown>> {
    const response = await this.fetchImpl(`${this.origin}/api/agents/${encodeURIComponent(agent)}/devices`, {
      method: 'GET',
      headers: { accept: 'application/json', ...(options.bearer ? { authorization: `Bearer ${options.bearer}` } : {}) },
      redirect: 'error',
      signal: options.signal ?? AbortSignal.timeout(TIMEOUT_MS),
    });
    const body = await readJson(response);
    if (!response.ok) throw errorFrom(response, body);
    return body;
  }
}

/**
 * An access token kept in memory and renewed a minute before it lapses.
 * Most callers need none: a signed request is enough. This is for the few
 * surfaces that take a bearer beside the signature.
 */
export class DeviceTokenSource {
  private current: DeviceToken | null = null;
  private pending: Promise<DeviceToken> | null = null;

  constructor(
    private readonly client: DeviceClient,
    private readonly key: DeviceIdentity,
    initial?: DeviceToken | null,
  ) {
    this.current = initial ?? null;
  }

  async get(): Promise<DeviceToken> {
    if (this.current && this.current.expiresAt - this.client.now() > 60) return this.current;
    if (!this.pending) {
      this.pending = this.client
        .refresh(this.key)
        .then((token) => {
          this.current = token;
          return token;
        })
        .finally(() => {
          this.pending = null;
        });
    }
    return this.pending;
  }

  /** Forget the token (after a sign-out, or a 401). */
  clear(): void {
    this.current = null;
  }
}
