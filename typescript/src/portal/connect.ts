/**
 * The reverse WebSocket bridge (U2), TypeScript edition — the TRANSPORT, not
 * an entry point.
 *
 * Speaks the platform's REAL `/ws` contract: `session.create` with
 * `{agent, token}`, `input.text` in (with full conversation history and a
 * payment token), `response.delta` / `response.done` out. This replaces the
 * three dead paths that previously claimed the job: `portal_register` (a
 * body the route's schema rejects), `PortalWSSkill` and the old
 * `PortalTransportSkill.exposeAgent` (both spoke a `register` protocol the
 * platform's `/ws` never handled — the frames were dropped on the floor).
 *
 * `runPortalBridge()` is deliberately NOT the documented way to put an agent
 * on the platform. It used to be exported as `connect(agent)`, a one-word
 * call that hid the lifecycle; what developers write now is
 * `new PortalConnectSkill()` on the agent and `serve()` — the skill owns this
 * loop (src/skills/transport/portal-connect/skill.ts).
 *
 * TWO CREDENTIALS, TOKEN FIRST (2026-09-23). The connection is opened either
 * with a per-agent platform token (`?token=`, and again in `session.create`),
 * or, when no token is configured, by SIGNING the handshake with the agent's
 * identity: the same RFC 9421 Web Bot Auth signature `signedFetch` puts on
 * every platform call (src/crypto/http-signature.ts), over `GET` on the
 * socket URL. The platform's `/ws` upgrade verifies it through the verifier
 * its HTTP routes use and keys the socket on the agent the signature proved,
 * so `session.create` then carries no token. Until this day the bridge
 * refused to start without a token even though the very same agent proved
 * its identity to the HTTP surface by signing, which meant a human had to
 * mint a key at `POST /api/agents/{id}/api-key` for an agent the platform
 * already knew. A token, when configured, is used exactly as before and wins
 * over an identity beside it. Signing needs the key set the platform fetches
 * from the agent URL, so a socket-only process with no served identity keeps
 * using a token; `checkPortalCredential` says so at startup.
 */

import type { IAgent } from '../core/types';
import { channelIdentityOf } from '../access/caller';
import type { Message } from '../uamp/types';
import { createExtensionMessage } from '../uamp/events';
import { assertSignableAgentUrl, signDeviceMessage, signMessage, type SigningIdentity } from '../crypto/http-signature';
import type { HeldKey } from '../crypto/identity';
import type { ArtifactRelay } from '../artifacts/relay';
import { resolveAgentCredential } from '../server/agent-credential';

/** `workspace.terminal` — the namespace on the portal's terminal envelope
 *  (lib/terminal/backend-webagentsd.ts). Mirrors
 *  src/transport/terminal/types.ts NAMESPACE/VERSION without importing that
 *  module, which is only loaded when terminal support is on. */
const TERMINAL_NAMESPACE = 'workspace.terminal';
const TERMINAL_VERSION = 1;

export interface PortalBridgeOptions {
  /** Portal URL — http(s) accepted (converted to ws(s)); `/ws` appended to a bare origin. Falls back to WEBAGENTS_PORTAL_URL / PORTAL_WS_URL. */
  portalUrl?: string;
  /** Per-agent token. Falls back to WEBAGENTS_AGENT_TOKEN. */
  token?: string;
  /**
   * The identity that signs the handshake when no token is configured (file
   * comment, "TWO CREDENTIALS"): `AgentIdentity`, or anything with an
   * `issuer` and `getHeldKeys()`. Its issuer must be an agent URL the
   * platform can fetch a key set from (public https; loopback is refused at
   * startup). `serve()` hands the agent its persisted identity
   * (`agent.identity`) and `PortalConnectSkill` passes it here, so under
   * `serve()` nothing needs setting.
   */
  identity?: SigningIdentity;
  /**
   * A device sign-in (`robutler agent login`): the device's key and the
   * agent's platform name. It signs the handshake in the device form (no
   * `Signature-Agent`; the platform already holds the key), so the agent
   * needs neither a token nor a public URL. Used when no token is configured
   * and the identity cannot sign. Left unset, the bridge looks for a stored
   * sign-in for this agent on this portal by itself.
   */
  device?: DeviceCredential;
  /** Ping interval seconds (default 55). */
  pingIntervalS?: number;
  /** Abort to disconnect and resolve `runPortalBridge()`. */
  signal?: AbortSignal;
  /**
   * Workspace `terminal` node support (the `workspace.terminal`
   * `extension.message` envelope the portal sends onto THIS socket —
   * lib/terminal/backend-webagentsd.ts). `true` constructs a default
   * `TerminalRouter`; pass an instance to share one across transports.
   * Default false: a host that does not own a PTY surface should not claim
   * the namespace (the portal's session-open timeout turns that into a
   * `peer_offline` close reason). An envelope that arrives while this is off
   * is WARNED about once, never dropped in silence.
   */
  terminal?: boolean | TerminalRouterLike;
  /**
   * Serve the platform's `blob.read` requests for published artifacts over
   * this connection (the artifacts relay, documented under protocols/artifacts).
   * With `dataConnection` (default true) the bridge also opens a second socket
   * for the bulk frames, signed or tokened like the first and declared with the
   * `UAMP-Connection: data` header, as soon as the control session exists, so
   * a large transfer never queues behind chat turns. The platform sends reads
   * on whichever connection it holds; the agent answers on the one the read
   * arrived on. The bridge attaches its control session to the relay, so
   * `relay.announceSet({ taskId, published })` announces a published set on
   * it (waiting for the session when the connection is not up yet), and the
   * platform's `artifact.error` for a refused announcement reaches
   * `relay.onAnnounceError`.
   */
  artifacts?: { relay: ArtifactRelay; dataConnection?: boolean };
  /** Reconnect on an unexpected close (default true). */
  autoReconnect?: boolean;
  /** Seconds between reconnect attempts (default 5). */
  reconnectDelayS?: number;
  /** Max consecutive reconnect attempts before giving up (default 10). */
  maxReconnectAttempts?: number;
  /**
   * How long one connection attempt may wait for the server to finish the
   * WebSocket handshake before it counts as failed (default 30 s). Without a
   * bound, a server that accepts the TCP connection and never answers the
   * upgrade leaves the attempt open for ever: no `open`, no `error`, no
   * `close`, so the reconnect loop never advances and the agent is silently
   * offline while its process looks healthy (observed for 37 hours on
   * 2026-10-19 to 2026-10-20, after "reconnecting (attempt 1)").
   */
  handshakeTimeoutMs?: number;
}

/** The slice of `TerminalRouter` `runPortalBridge()` uses (kept structural so the
 *  router module is only loaded when terminal support is actually on). */
export interface TerminalRouterLike {
  handlePayload(
    payload: unknown,
    send: (payload: unknown) => void,
    opts?: { extension_version?: number },
  ): Promise<void>;
  shutdown(reason: string): Promise<void>;
}

export class PortalCredentialError extends Error {}

/** The run metadata key the bridge puts a relayed turn's platform session id under. */
export const PORTAL_TURN_METADATA_KEY = 'portalTurn';

/** The platform turn a run serves: the session id the platform relayed it under. */
export interface PortalTurn {
  sessionId: string;
}

/**
 * The platform turn the current run serves, from its context (`ctx`, as a
 * tool or hook receives it), or null when the run did not come over the
 * portal bridge. Pass `sessionId` to `relay.announceSet` so a set the turn
 * produced is bound to the chat the turn came from.
 */
export function portalTurnOf(ctx: unknown): PortalTurn | null {
  const metadata = (ctx as { metadata?: unknown } | null | undefined)?.metadata;
  const turn = metadata && typeof metadata === 'object' ? (metadata as Record<string, unknown>)[PORTAL_TURN_METADATA_KEY] : undefined;
  const sessionId = turn && typeof turn === 'object' ? (turn as { sessionId?: unknown }).sessionId : undefined;
  return typeof sessionId === 'string' && sessionId ? { sessionId } : null;
}

function envVar(name: string): string | undefined {
  return typeof process !== 'undefined' ? process.env?.[name] : undefined;
}

/**
 * The caller of a relayed turn, as the PLATFORM asserts it on the
 * `input.text` frame (`caller: { user_id, tier, username? }`, S-248,
 * 2026-09-26), as the run's `auth` overlay. Until this day every relayed turn
 * ran anonymous, so the agent could not tell its owner from a stranger.
 *
 * Trusted because this socket authenticated to the platform (a per-agent
 * token or the signed handshake) and only the platform writes frames on it.
 * Never read from `messages`, `context` or anything else in the body, which
 * a person or a model could have shaped. A missing or malformed field runs
 * the turn anonymous, so owner-only tools stay closed rather than open.
 * `tier` is `owner` only when the platform says the sender owns this agent;
 * every other verified sender is `user`, and the access block (ADR-0045)
 * places it by the `user:<id>` and `user:@<handle>` principals it carries,
 * and by `channel:<type>:<sender id>` when the platform relayed the turn from
 * a connected channel (`caller.channel`, plan item 2.2).
 * The Python twin is `portal_caller_auth` in `portal_connect/skill.py`.
 */
export function portalCallerAuth(raw: unknown): Record<string, unknown> | undefined {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return undefined;
  const { user_id, tier, username, channel } = raw as { user_id?: unknown; tier?: unknown; username?: unknown; channel?: unknown };
  if (typeof user_id !== 'string' || !user_id) return undefined;
  if (tier !== 'owner' && tier !== 'user') return undefined;
  // The channel the sender wrote from (plan item 2.2), for a user-tier caller
  // only: the owner is the owner whatever channel they wrote from. A field
  // that is not well formed is dropped and the caller stays a plain user.
  const relayed = tier === 'user' ? channelIdentityOf(channel) : null;
  return {
    authenticated: true,
    scope: tier,
    user_id,
    ...(typeof username === 'string' && username ? { username } : {}),
    ...(relayed ? { channel: relayed } : {}),
    provider: 'portal',
  };
}

/** Resolve the portal WS URL from an option or the environment. */
export function resolvePortalWsUrl(configured?: string): string {
  let raw = (
    configured ||
    envVar('WEBAGENTS_PORTAL_URL') ||
    envVar('PORTAL_WS_URL') ||
    'wss://robutler.ai/ws'
  ).trim();
  if (raw.startsWith('https://')) raw = 'wss://' + raw.slice('https://'.length);
  else if (raw.startsWith('http://')) raw = 'ws://' + raw.slice('http://'.length);
  const schemeEnd = raw.indexOf('://');
  const rest = schemeEnd === -1 ? raw : raw.slice(schemeEnd + 3);
  if (!rest.includes('/')) raw = raw.replace(/\/+$/, '') + '/ws';
  return raw;
}

function decodeJwtClaims(token: string): Record<string, unknown> {
  try {
    const parts = token.split('.');
    if (parts.length < 2) return {};
    const b64 = parts[1].replace(/-/g, '+').replace(/_/g, '/');
    const padded = b64 + '='.repeat((4 - (b64.length % 4)) % 4);
    const decoded =
      typeof Buffer !== 'undefined'
        ? Buffer.from(padded, 'base64').toString()
        : atob(padded);
    return JSON.parse(decoded) as Record<string, unknown>;
  } catch {
    return {};
  }
}

/**
 * Refuse — at startup, with the fix in the message — the credential shape
 * that costs people days: an owner key with no agent binding (F-045). A
 * per-agent key from POST /api/agents/{id}/api-key carries an `agent_id`
 * claim; a generic owner key does not, and with it the socket registers
 * under the OWNER, the router never finds the agent's session, and the
 * daemon idles forever while every observable looks healthy.
 *
 * Set WEBAGENTS_ALLOW_UNBOUND_TOKEN=1 to bypass (custom deployments only).
 */
export function checkAgentToken(token: string | undefined): asserts token is string {
  if (!token) throw new PortalCredentialError(NO_CREDENTIAL_MESSAGE);
  if (envVar('WEBAGENTS_ALLOW_UNBOUND_TOKEN') === '1') return;
  const claims = decodeJwtClaims(token);
  if (Object.keys(claims).length === 0) return; // not a readable JWT; let the platform judge
  if (!claims.agent_id) {
    throw new PortalCredentialError(
      `The configured token is not bound to an agent: its subject is '${String(
        claims.sub ?? '?',
      )}' and it carries no agent_id claim. This is an owner/account key — ` +
        'the platform will accept the connection and then never route a ' +
        'single message to this agent. Fix: mint a per-agent key with ' +
        'POST /api/agents/{id}/api-key (the returned JWT carries agent_id) ' +
        'and put THAT in WEBAGENTS_AGENT_TOKEN.',
    );
  }
}

/**
 * The startup sentence for a bridge with nothing to present. Names BOTH ways
 * in, because the reader may have either problem: an agent served at a
 * public https URL signs and needs no token at all; a socket-only process, or
 * one served from a loopback address, needs the token.
 */
const NO_CREDENTIAL_MESSAGE =
  'No portal credential for this agent. Either serve it through serve() at a public https URL ' +
  '(set publicUrl / WEBAGENTS_PUBLIC_URL), so its signing identity opens the socket and no token is ' +
  "needed; or run `webagents publish` in the agent's directory, which stores the agent's key where " +
  'this bridge finds it; or set WEBAGENTS_AGENT_TOKEN to a per-agent key; or, on a device with no ' +
  'public URL, sign in once with `robutler agent login <agent>`.';

/** A device sign-in as the bridge uses it: the key that signs, and the agent's name on the platform. */
export interface DeviceCredential {
  key: HeldKey;
  /** The agent's platform username, as the sign-in recorded it. */
  username?: string;
}

/**
 * What a bridge may present: a per-agent token, an identity that signs, a
 * device sign-in, or several. The token wins; then an identity the platform
 * can verify; then the device sign-in.
 */
export interface PortalCredential {
  token?: string;
  identity?: SigningIdentity;
  device?: DeviceCredential;
}

/** Whether the identity can sign for the platform: it has a public https agent URL. */
function identityCanSign(identity: SigningIdentity | undefined): identity is SigningIdentity {
  if (!identity) return false;
  try {
    assertSignableAgentUrl(identity.issuer);
    return true;
  } catch {
    return false;
  }
}

/**
 * The stored device sign-in for an agent on the portal a socket URL names,
 * or `undefined`. Looked for only when nothing else is configured.
 */
export async function findDeviceCredential(agentName: string, portalWsUrl: string): Promise<DeviceCredential | undefined> {
  try {
    const { loadDeviceSignIn } = await import('./device-store.js');
    const httpUrl = portalWsUrl.replace(/^wss:/i, 'https:').replace(/^ws:/i, 'http:');
    const found = await loadDeviceSignIn(agentName, httpUrl);
    return found ? { key: found.identity, username: found.signIn.username } : undefined;
  } catch {
    return undefined;
  }
}

/**
 * Refuse, at startup and with the fix in the message, a bridge that cannot
 * possibly connect (file comment, "TWO CREDENTIALS"). A token, when present,
 * is judged by `checkAgentToken` exactly as before. With no token, the
 * identity must be one the platform can verify: its issuer is the agent URL
 * the key set is fetched from, so a loopback or plaintext issuer is refused
 * HERE with the variable to set, rather than as a bare 4001 from the
 * platform after the socket opened. With neither, `NO_CREDENTIAL_MESSAGE`.
 */
export function checkPortalCredential(credential: PortalCredential): void {
  if (credential.token) {
    checkAgentToken(credential.token);
    return;
  }
  if (credential.device && !identityCanSign(credential.identity)) return;
  if (credential.identity) {
    try {
      assertSignableAgentUrl(credential.identity.issuer);
    } catch (err) {
      throw new PortalCredentialError(
        `This agent's identity cannot sign the portal handshake: ${(err as Error).message}. ` +
          'The platform fetches the key set from the agent URL, so either serve the agent at a public ' +
          'https URL (set publicUrl / WEBAGENTS_PUBLIC_URL), or set WEBAGENTS_AGENT_TOKEN to a per-agent ' +
          'API key minted with POST /api/agents/{id}/api-key.',
      );
    }
    return;
  }
  throw new PortalCredentialError(NO_CREDENTIAL_MESSAGE);
}

/**
 * The signature headers for one handshake: `GET` on the socket URL, signed as
 * `signedFetch` signs a platform call. The covered components are
 * `@method`, `@authority`, `@path` and `@query` (a GET has no body, so no
 * `content-digest`); the scheme is not among them, so the http(s) spelling
 * of the ws(s) URL signs for exactly the request the WebSocket client sends:
 * same host (the default port omitted, as `Host` carries it), same path,
 * same query. ONE SIGNATURE PER ATTEMPT: the nonce is single-use and the
 * window sixty seconds, so a header set kept across a reconnect would be
 * `signature_replayed` or `signature_expired`.
 */
export async function signPortalUpgrade(
  identity: SigningIdentity,
  wsUrl: string,
): Promise<Record<string, string>> {
  const httpUrl = wsUrl.replace(/^wss:/i, 'https:').replace(/^ws:/i, 'http:');
  const signed = await signMessage(identity, { method: 'GET', url: httpUrl });
  return { ...signed.headers } as Record<string, string>;
}

/**
 * The same for a device sign-in: `GET` on the socket URL in the device form,
 * so `Signature-Input` and `Signature` and no `Signature-Agent`. One
 * signature per attempt, as above.
 */
export async function signPortalUpgradeAsDevice(key: HeldKey, wsUrl: string): Promise<Record<string, string>> {
  const httpUrl = wsUrl.replace(/^wss:/i, 'https:').replace(/^ws:/i, 'http:');
  const signed = await signDeviceMessage(key, { method: 'GET', url: httpUrl });
  return { ...signed.headers } as Record<string, string>;
}

interface WsLike {
  send(data: string | Uint8Array): void;
  close(): void;
  on(event: string, cb: (...args: unknown[]) => void): void;
}

/**
 * Run the reverse WS bridge for one agent until `options.signal` aborts (or
 * the socket closes without reconnection); with no signal it runs for the
 * process lifetime. Callers own the lifecycle — `PortalConnectSkill` starts
 * this from the agent/server lifecycle and aborts it on cleanup.
 */
export async function runPortalBridge(
  agent: IAgent,
  options: PortalBridgeOptions = {},
): Promise<void> {
  // Found rather than configured (2026-09-24, `server/agent-credential.ts`):
  // the explicit token, then WEBAGENTS_AGENT_TOKEN, then the key `publish` or
  // `deploy` stored for the agent this directory is linked to. Agent-bound
  // sources only; the older names often hold owners' keys, which
  // `checkAgentToken` refuses.
  const resolved = await resolveAgentCredential(agent.name, { explicit: options.token });
  const configuredToken = resolved?.token;
  const identity = options.identity;
  const wsUrl = resolvePortalWsUrl(options.portalUrl);
  // A device sign-in is the last resort: looked for only when there is no
  // token and no identity the platform could verify.
  const device: DeviceCredential | undefined =
    configuredToken || identityCanSign(identity) ? undefined : (options.device ?? (await findDeviceCredential(agent.name, wsUrl)));
  checkPortalCredential({ token: configuredToken, identity, device });
  // Token first (file comment): a configured token is the credential, and
  // the identity signs only when there is none. Bound to plain values here
  // so the per-connection closure below reads one decision, not two options.
  const token: string | undefined = configuredToken || undefined;
  const signUpgrade: ((url: string) => Promise<Record<string, string>>) | undefined = token
    ? undefined
    : device
      ? (url) => signPortalUpgradeAsDevice(device.key, url)
      : identity
        ? (url) => signPortalUpgrade(identity, url)
        : undefined;
  // The name every frame uses for this agent. A per-agent key carries
  // `agent_name`, the platform username `<owner>.<name>`, while the code
  // calls the agent `<name>`; the platform resolves the key's name, so both
  // `session.create` and the data connection's `data.hello` send it. On a
  // signed connection the signature names the agent and the code's name is
  // used.
  const claimedName = token ? decodeJwtClaims(token).agent_name : undefined;
  const platformAgentName =
    typeof claimedName === 'string' && claimedName && claimedName !== agent.name
      ? claimedName
      : !token && device?.username
        ? device.username
        : agent.name;
  const pingIntervalMs = (options.pingIntervalS ?? 55) * 1000;
  const autoReconnect = options.autoReconnect ?? true;
  const reconnectDelayMs = (options.reconnectDelayS ?? 5) * 1000;
  const maxReconnectAttempts = options.maxReconnectAttempts ?? 10;
  const handshakeTimeout = options.handshakeTimeoutMs ?? 30_000;

  const { WebSocket } = (await import('ws')) as unknown as {
    WebSocket: new (url: string, options?: { headers?: Record<string, string>; handshakeTimeout?: number }) => WsLike;
  };

  const initFn = (agent as { initialize?: () => Promise<void> }).initialize;
  if (typeof initFn === 'function') await initFn.call(agent);

  // The caller may stop the bridge while agent initialization is pending.
  // Do not open a socket after that cancellation.
  if (options.signal?.aborted) return;

  const sessions = new Map<string, string>(); // session_id -> agent string
  const inflight = new Map<string, AbortController>(); // session_id -> abort

  // Workspace terminal router: constructed at most once, lazily, and only
  // when terminal support is on — the module reaches for a Tauri PTY host.
  let terminal: TerminalRouterLike | null =
    options.terminal && typeof options.terminal === 'object' ? options.terminal : null;
  let terminalWarned = false;
  const ensureTerminal = async (): Promise<TerminalRouterLike | null> => {
    if (terminal) return terminal;
    if (options.terminal !== true) return null;
    const { TerminalRouter } = await import('../transport/terminal/index.js');
    terminal = new TerminalRouter() as unknown as TerminalRouterLike;
    return terminal;
  };

  let stopped = false;
  options.signal?.addEventListener('abort', () => {
    stopped = true;
  });

  const sleep = (ms: number): Promise<void> =>
    new Promise((resolve) => {
      const timer = setTimeout(resolve, ms);
      options.signal?.addEventListener('abort', () => {
        clearTimeout(timer);
        resolve();
      });
    });

  let attempts = 0;
  for (;;) {
    await runOneConnection();
    if (stopped || !autoReconnect) break;
    if (attempts >= maxReconnectAttempts) {
      console.error(
        `[webagents] giving up after ${attempts} reconnect attempts to ${wsUrl}`,
      );
      break;
    }
    attempts += 1;
    console.warn(`[webagents] disconnected; reconnecting (attempt ${attempts})`);
    await sleep(reconnectDelayMs);
    if (stopped) break;
  }
  if (terminal) await terminal.shutdown('portal_disconnect');

  /**
   * One socket lifetime. Resolves when it closes (or the caller aborts);
   * never rejects — a dropped socket is a reconnect, not the end of the
   * bridge. Before this, a single `close` resolved `connect()` for the whole
   * process lifetime: the agent stayed up and silent forever.
   */
  async function runOneConnection(): Promise<void> {
    // Signed HERE, per attempt, never once for the loop (`signPortalUpgrade`
    // says why). A signer that cannot sign (a key that failed to load) is
    // logged and counted as a failed attempt, so the reconnect budget bounds
    // it instead of a silent spin.
    let headers: Record<string, string> | undefined;
    if (signUpgrade) {
      try {
        headers = await signUpgrade(wsUrl);
      } catch (err) {
        console.error(
          `[webagents] could not sign the portal handshake: ${err instanceof Error ? err.message : String(err)}`,
        );
        return;
      }
    }
    if (stopped) return;
    return new Promise<void>((resolve) => {
      // `handshakeTimeout` bounds the attempt (see the option): a stalled
      // upgrade becomes an `error` ("Opening handshake has timed out"), which
      // finishes this attempt and lets the loop try again.
      const ws = token
        ? new WebSocket(`${wsUrl}?token=${encodeURIComponent(token)}`, { handshakeTimeout })
        : new WebSocket(wsUrl, { headers, handshakeTimeout });
      let pingTimer: ReturnType<typeof setInterval> | null = null;
      let settled = false;

      // The artifacts relay: reads may arrive on this (control) socket or on
      // the data socket below; each answers on the socket it came in on.
      const relay = options.artifacts?.relay ?? null;
      const controlRelaySocket = { send: (data: string | Uint8Array) => ws.send(data) };
      let dataWs: WsLike | null = null;
      let dataAttempts = 0;
      let dataWanted = false;

      const openDataConnection = async (): Promise<void> => {
        if (!relay || options.artifacts?.dataConnection === false || settled || dataWs) return;
        dataWanted = true;
        let dataHeaders: Record<string, string> = { 'UAMP-Connection': 'data' };
        // The signature covers `@query`, so it is made over the exact URL this
        // socket dials, query included; a signature over the bare socket URL
        // does not verify for `?conn=data`.
        const dataUrl = token ? `${wsUrl}?token=${encodeURIComponent(token)}&conn=data` : `${wsUrl}?conn=data`;
        if (signUpgrade) {
          try {
            dataHeaders = { ...(await signUpgrade(dataUrl)), ...dataHeaders };
          } catch (err) {
            console.error(`[webagents] could not sign the data connection: ${err instanceof Error ? err.message : String(err)}`);
            return;
          }
        }
        if (settled || dataWs) return;
        const sock = new WebSocket(dataUrl, { headers: dataHeaders, handshakeTimeout });
        dataWs = sock;
        const dataRelaySocket = { send: (data: string | Uint8Array) => sock.send(data) };
        sock.on('open', () => {
          dataAttempts = 0;
          sock.send(
            JSON.stringify({
              type: 'data.hello',
              event_id: `evt_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`,
              timestamp: Date.now(),
              uamp_version: '1.0',
              agent: platformAgentName,
            }),
          );
        });
        sock.on('message', (raw: unknown) => {
          if (typeof raw !== 'string' && !Buffer.isBuffer(raw)) return;
          let m: Record<string, unknown>;
          try {
            m = JSON.parse(String(raw)) as Record<string, unknown>;
          } catch {
            return;
          }
          if (typeof m.type !== 'string') return;
          if (relay.handleFrame(dataRelaySocket, m)) return;
          if (m.type === 'data.error') {
            const error = (m.error ?? {}) as { code?: string; message?: string };
            console.error(`[webagents] data connection refused code=${error.code}: ${error.message}`);
          }
        });
        sock.on('error', () => {
          /* the close that follows reconnects */
        });
        sock.on('close', () => {
          relay.socketClosed(dataRelaySocket);
          if (dataWs === sock) dataWs = null;
          if (settled || !dataWanted || dataAttempts >= maxReconnectAttempts) return;
          dataAttempts += 1;
          setTimeout(() => {
            void openDataConnection();
          }, reconnectDelayMs);
        });
      };

      const finish = () => {
        if (settled) return;
        settled = true;
        if (pingTimer) clearInterval(pingTimer);
        dataWanted = false;
        if (relay) relay.socketClosed(controlRelaySocket);
        if (dataWs) {
          try {
            dataWs.close();
          } catch {
            /* closing */
          }
          dataWs = null;
        }
        resolve();
      };

      const onAbort = () => {
        try {
          ws.close();
        } catch {
          /* closing */
        }
        finish();
      };
      options.signal?.addEventListener('abort', onAbort);

      ws.on('open', () => {
        attempts = 0; // a successful connection resets the backoff budget
        // On a signed connection the platform keyed the socket on the agent
        // the signature proved, and `session.create` for THAT agent needs no
        // token (rule R0 in the platform's handler); any token here would be
        // judged by the token rules instead, so none is sent.
        // The key names the agent, so the session uses that name
        // (`platformAgentName` above): the local name would be answered
        // `session.error agent_not_found`. Mirrors
        // `portal_connect/skill.py:_send_session_create`. This bridge serves
        // exactly one agent, so turns need no mapping back.
        const sessionAgent = platformAgentName;
        if (sessionAgent !== agent.name) {
          console.log(
            `[webagents] agent '${agent.name}' is '${sessionAgent}' on the platform (named by its key)`,
          );
        }
        ws.send(
          JSON.stringify({
            type: 'session.create',
            event_id: `evt_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`,
            timestamp: Date.now(),
            uamp_version: '1.0',
            session: token ? { agent: sessionAgent, token } : { agent: sessionAgent },
          }),
        );
        pingTimer = setInterval(() => {
          try {
            ws.send(JSON.stringify({ type: 'ping', event_id: `evt_${Date.now().toString(36)}`, timestamp: Date.now() }));
          } catch {
            /* socket closing */
          }
        }, pingIntervalMs);
      });

      ws.on('error', (err: unknown) => {
        console.error(
          `[webagents] socket error: ${err instanceof Error ? err.message : String(err)}`,
        );
        finish();
      });
      ws.on('close', () => finish());

      ws.on('message', (raw: unknown) => {
        // The platform never sends binary frames here; a `blob.data` frame
        // travels the other way.
        if (typeof raw !== 'string' && !Buffer.isBuffer(raw)) return;
        void handleFrame(String(raw));
      });

      async function handleFrame(text: string): Promise<void> {
        let m: Record<string, unknown>;
        try {
          m = JSON.parse(text) as Record<string, unknown>;
        } catch {
          return;
        }

        // BROADCAST discrimination: the wrapped chat envelope
        // {event, chatId, _origin, _portal} is a COPY of what happened, fanned
        // out to everyone on the user's channel. It must never start a run —
        // both shapes arrive for the same turn, so treating message.created as
        // work runs the model twice and bills twice.
        if (typeof m.type !== 'string') {
          return;
        }

        // Artifact reads on the control socket (`blob.read`, `blob.credit`,
        // `blob.cancel`) are the relay's; it answers on this socket.
        if (relay && relay.handleFrame(controlRelaySocket, m)) return;

        switch (m.type) {
          case 'session.created': {
            const sid = m.session_id as string | undefined;
            const session = (m.session ?? {}) as { agent?: string };
            if (sid && session.agent) sessions.set(sid, session.agent);
            console.log(`[webagents] session.created for ${session.agent ?? agent.name}`);
            // The relay announces on this session (`relay.announceSet`), and
            // forgets it when this socket closes (`finish` below).
            if (relay && sid) relay.attachControl(controlRelaySocket, sid, session.agent ?? agent.name);
            // Artifacts to serve: open the data connection now, so the first
            // read never waits for a handshake.
            void openDataConnection();
            return;
          }
          case 'session.error': {
            // The primary observable for a refused connect credential.
            const error = (m.error ?? {}) as { code?: string; message?: string };
            console.error(
              `[webagents] session.error code=${error.code}: ${error.message}`,
            );
            return;
          }
          case 'session.end': {
            const sid = m.session_id as string | undefined;
            if (sid) {
              sessions.delete(sid);
              inflight.get(sid)?.abort();
              inflight.delete(sid);
            }
            return;
          }
          case 'extension.message': {
            // The workspace `terminal` node. The portal sends exactly
            // `{type:'extension.message', namespace:'workspace.terminal',
            // extension_version, payload}` onto THIS socket
            // (lib/terminal/backend-webagentsd.ts -> sendToAgent). Without
            // this branch the frame hit `default: return` and the terminal
            // silently never opened.
            if (m.namespace !== 'workspace.terminal') {
              console.warn(`[webagents] unhandled extension namespace: ${String(m.namespace)}`);
              return;
            }
            const router = await ensureTerminal();
            if (!router) {
              if (!terminalWarned) {
                terminalWarned = true;
                console.warn(
                  '[webagents] received a workspace.terminal envelope but terminal ' +
                    'support is off. Pass `new PortalConnectSkill({ terminal: true })` (or a ' +
                    'TerminalRouter) on a host that owns a PTY surface; the portal will ' +
                    'otherwise time the session out as peer_offline.',
                );
              }
              return;
            }
            const payload = m.payload;
            if (!payload || typeof payload !== 'object') return; // malformed, drop
            const send = (out: unknown) => {
              try {
                ws.send(
                  JSON.stringify(
                    createExtensionMessage(TERMINAL_NAMESPACE, out, { version: TERMINAL_VERSION }),
                  ),
                );
              } catch (e) {
                console.warn(`[webagents] terminal send failed: ${(e as Error).message}`);
              }
            };
            try {
              await router.handlePayload(payload, send, {
                extension_version: (m.extension_version as number | undefined) ?? 1,
              });
            } catch (err) {
              console.warn(`[webagents] terminal handler error: ${(err as Error).message}`);
            }
            return;
          }
          case 'response.cancel': {
            const sid = m.session_id as string | undefined;
            if (sid) {
              inflight.get(sid)?.abort();
              inflight.delete(sid);
              ws.send(
                JSON.stringify({
                  type: 'response.cancelled',
                  event_id: `evt_${Date.now().toString(36)}`,
                  timestamp: Date.now(),
                  session_id: sid,
                }),
              );
            }
            return;
          }
          case 'input.text': {
            const sid = m.session_id as string | undefined;
            if (!sid) return;
            // Unknown sid: fall back to the frame's own `agent` field (the
            // multi-pod dispatch prerequisite — a per-request sid never
            // appears in a local session.created). INERT TODAY: no portal
            // emitter sets `agent` on the frame yet (sendInputToAgentSession
            // omits it; dispatchInputToAgent carries agentId on the Redis
            // wrapper, not the frame). Parser half only, until M5 lands.
            if (!sessions.has(sid)) {
              const frameAgent = m.agent as string | undefined;
              if (frameAgent) sessions.set(sid, frameAgent);
            }
            const abort = new AbortController();
            inflight.set(sid, abort);
            const rid = `resp_${Date.now().toString(36)}`;
            try {
              // Sanitise FIRST, then fall back. A history of only `role:'tool'`
              // rows (or assistant rows with no text) sanitises to nothing, and
              // the pre-sanitise check let that through as `runStreaming([])`.
              // Mirrors the Python guard in portal_connect/skill.py.
              let messages = sanitizeMessages(
                Array.isArray(m.messages) ? (m.messages as Message[]) : [],
              );
              if (messages.length === 0) {
                messages = [{ role: 'user', content: String(m.text ?? '') }] as Message[];
              }
              // Who is calling: the platform's assertion on the frame, or
              // anonymous (`portalCallerAuth`). Read from the frame's own
              // `caller` field only.
              const auth = portalCallerAuth(m.caller);
              // The session id the platform relayed this turn under rides on
              // the run (`context.metadata.portalTurn`, read with
              // `portalTurnOf`), so work the turn starts can name it: an
              // artifact set announced with `relay.announceSet({ sessionId })`
              // is then bound to the chat this turn came from.
              const runOptions = { ...(auth ? { auth } : {}), metadata: { [PORTAL_TURN_METADATA_KEY]: { sessionId: sid } } };
              for await (const chunk of agent.runStreaming(messages, runOptions)) {
                if (abort.signal.aborted) break;
                // TS BaseAgent yields StreamChunk {type:'delta', delta};
                // OpenAI-compatible generators yield choices[].delta.content.
                const c = chunk as {
                  type?: string;
                  delta?: string;
                  choices?: Array<{ delta?: { content?: string } }>;
                };
                const t =
                  (c.type === 'delta' && typeof c.delta === 'string' ? c.delta : undefined) ??
                  c.choices?.[0]?.delta?.content;
                if (t) {
                  ws.send(
                    JSON.stringify({
                      type: 'response.delta',
                      event_id: `evt_${Date.now().toString(36)}`,
                      timestamp: Date.now(),
                      session_id: sid,
                      response_id: rid,
                      delta: { type: 'text', text: t },
                    }),
                  );
                }
              }
              if (!abort.signal.aborted) {
                ws.send(
                  JSON.stringify({
                    type: 'response.done',
                    event_id: `evt_${Date.now().toString(36)}`,
                    timestamp: Date.now(),
                    session_id: sid,
                    response_id: rid,
                  }),
                );
              }
            } catch (err) {
              ws.send(
                JSON.stringify({
                  type: 'response.error',
                  event_id: `evt_${Date.now().toString(36)}`,
                  timestamp: Date.now(),
                  session_id: sid,
                  response_id: rid,
                  error: { code: 'agent_error', message: (err as Error).message },
                }),
              );
            } finally {
              if (inflight.get(sid) === abort) inflight.delete(sid);
            }
            return;
          }
          default:
            return; // pong, session.updated, payment.*, ...
        }
      }
    });
  }
}

/**
 * Reduce the platform's conversation history to plain OpenAI-shaped turns —
 * drops `role:'tool'` rows and non-text content parts, mirroring the Python
 * `sanitize_portal_messages`.
 */
export function sanitizeMessages(raw: Message[]): Message[] {
  const PLAIN = new Set(['system', 'user', 'assistant', 'developer']);
  const out: Message[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const role = (item as { role?: string }).role;
    if (!role || !PLAIN.has(role)) continue;
    let content = (item as { content?: unknown }).content;
    if (Array.isArray(content)) {
      content = content
        .filter((p): p is { type: string; text?: string } => !!p && typeof p === 'object' && (p as { type?: string }).type === 'text')
        .map((p) => p.text ?? '')
        .join('');
    }
    if (content == null) content = '';
    const text = typeof content === 'string' ? content : String(content);
    if (!text.trim()) continue;
    out.push({ role, content: text } as Message);
  }
  return out;
}
