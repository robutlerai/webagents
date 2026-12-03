/**
 * `robutler agent`: sign a device in as one of your agents.
 *
 *   agent login <@agent|id> [--name <device name>] [--no-qr] [--portal <url>]
 *   agent logout <@agent|id> [--portal <url>]
 *   agent devices <@agent|id> [--portal <url>]
 *
 * THE SECURITY MODEL, in plain words:
 *
 *  - A KEY PER DEVICE. `login` makes a new Ed25519 key on this device, every
 *    time. The private key never leaves it: it is kept in the operating
 *    system's keystore (or an owner-only file where there is none).
 *  - THE OWNER APPROVES. The device shows a short code and a fingerprint of
 *    its key. The agent's owner opens the address in a browser, signs in,
 *    checks the fingerprint and allows it. Nothing on the device can approve
 *    itself, and this command never opens the browser for you: the person
 *    who allows it should be looking at this device.
 *  - SIGN OUT ENDS ACCESS. `logout` (or "Sign out" in the agent's settings)
 *    ends everything that key could do, at once. A key is bound once, so
 *    signing in again always makes a new one.
 *
 * What the commands will not do: follow a redirect with a signed request,
 * print the private key or an access token, show an address on any host but
 * the portal's own, or call a sign-out done when the platform did not say so.
 *
 * `runAgent` takes everything it touches as `AgentDeps`, so the tests drive
 * every command against a local server with no network and no keystore.
 */

import * as os from 'node:os';

import { AppCliError, clean } from './app-api';
import { DeviceIdentity, normalizeUserCode } from '../crypto/device-identity';
import { DeviceApiError, DeviceClient, type DeviceAuthorization, type DeviceInfo } from '../portal/device-login';
import { DeviceStore, portalHost, type DeviceSignIn } from '../portal/device-store';
import { jsonFailureLine } from './output';

export const AGENT_USAGE = `robutler agent - sign a device in as one of your agents

Usage:
  robutler agent <command> <@agent|id> [options]

Commands:
  login <@agent|id>             Sign this device in as the agent (its owner allows it in a browser)
  logout <@agent|id>            Sign this device out and remove its key
  devices <@agent|id>           List the devices signed in as the agent

Options:
      --portal <url>            The portal to use instead of the configured one
      --json                    One JSON document on stdout, diagnostics on stderr
  -h, --help                    Show this help

  login:    --name <device name>  --no-qr
`;

export interface AgentDeps {
  env: Record<string, string | undefined>;
  /** The configured portal's origin. `--portal` overrides it. */
  baseUrl: string;
  /** The person's own CLI sign-in, or null. Sent only by `devices`. */
  token: string | null;
  /** Standard output: results. */
  out(line: string): void;
  /** Standard error: everything a pipeline should not capture. */
  err(line: string): void;
  /** Whether standard output is a terminal: a QR is drawn only there. */
  isTTY: boolean;
  fetch?: typeof fetch;
  /** Where sign-ins are kept. Default: the keystore and `~/.robutler/agents.json`. */
  store?: DeviceStore;
  /** Draw a QR of `text` for a terminal, or null when it cannot be drawn. */
  qr?(text: string): Promise<string | null>;
  /** Seams for the tests: the wait between polls, the clock, the device's name and a key maker. */
  sleep?(ms: number, signal?: AbortSignal): Promise<void>;
  now?(): number;
  hostname?(): string;
  newKey?(): Promise<DeviceIdentity>;
  /** This SDK's name and version, sent as `device_info.sdk`. */
  sdk?: string;
}

// ---------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------

const VALUE_FLAGS = new Set(['--name', '--portal']);
const BOOL_FLAGS = new Set(['--json', '--no-qr']);

interface Parsed {
  words: string[];
  flags: Map<string, string | true>;
  help: boolean;
}

function usage(message: string): AppCliError {
  return new AppCliError('usage', message, 'Run `robutler agent --help`.', 2);
}

export function parseAgentArgs(argv: string[]): Parsed {
  const words: string[] = [];
  const flags = new Map<string, string | true>();
  let help = false;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '-h' || arg === '--help') {
      help = true;
    } else if (VALUE_FLAGS.has(arg)) {
      if (i + 1 >= argv.length) throw usage(`Missing value for ${arg}`);
      flags.set(arg, argv[++i]);
    } else if (BOOL_FLAGS.has(arg)) {
      flags.set(arg, true);
    } else if (arg.startsWith('-') && arg !== '-') {
      throw usage(`Unknown option: ${clean(arg, 60)}`);
    } else {
      words.push(arg);
    }
  }
  return { words, flags, help };
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

interface Ctx {
  deps: AgentDeps;
  client: DeviceClient;
  store: DeviceStore;
  flags: Parsed['flags'];
  json: boolean;
  /** A line for a person: standard output, or standard error under `--json`. */
  say(line: string): void;
}

/** Run `robutler agent <argv>`. Returns the process exit code. */
export async function runAgent(argv: string[], deps: AgentDeps): Promise<number> {
  let json = argv.includes('--json');
  try {
    const parsed = parseAgentArgs(argv);
    json = parsed.flags.get('--json') === true;
    if (parsed.help || parsed.words.length === 0) {
      deps.out(AGENT_USAGE);
      return parsed.help ? 0 : 2;
    }
    const portal = parsed.flags.get('--portal');
    let client: DeviceClient;
    try {
      client = new DeviceClient({
        portalUrl: typeof portal === 'string' ? portal : deps.baseUrl,
        fetch: deps.fetch,
        ...(deps.now ? { now: deps.now } : {}),
        ...(deps.sleep ? { sleep: deps.sleep } : {}),
      });
    } catch {
      throw usage('--portal takes an http(s) address, like https://robutler.ai');
    }
    const ctx: Ctx = {
      deps,
      client,
      store: deps.store ?? new DeviceStore(),
      flags: parsed.flags,
      json,
      say: (line) => (json ? deps.err(line) : deps.out(line)),
    };
    const [command, agent, ...extra] = parsed.words;
    if (!['login', 'logout', 'devices'].includes(command)) throw usage(`Unknown command: agent ${clean(command, 60)}`);
    if (!agent) throw usage(`Name the agent: robutler agent ${command} <@agent|id>`);
    if (extra.length) throw usage(`Unexpected argument: ${clean(extra[0], 60)}`);
    if (agent.length > 128) throw usage('An agent name or id is at most 128 characters.');
    const data = command === 'login' ? await login(ctx, agent) : command === 'logout' ? await logout(ctx, agent) : await devices(ctx, agent);
    if (json) deps.out(JSON.stringify({ ok: true, data }, null, 2));
    return 0;
  } catch (error) {
    const e = toCliError(error);
    if (json) {
      deps.out(JSON.stringify({ ok: false, error: { code: e.code, message: e.message, ...(e.fix ? { fix: e.fix } : {}) } }, null, 2));
      deps.err(jsonFailureLine(e.message, e.fix));
    } else {
      deps.err(e.message);
      if (e.fix) deps.err(e.fix);
    }
    return e.exitCode;
  }
}

const FIXES: Record<string, string> = {
  agent_not_found: 'Check the name (`@agent`) or id, and that the agent is yours and active.',
  rate_limited: 'Wait a few minutes and try again.',
  not_ready: 'Signing a device in is not available on this portal yet.',
  access_denied: 'Run `robutler agent login` again if that was a mistake.',
  expired_token: 'Run `robutler agent login` again; a code lasts ten minutes.',
  signature_expired: "Check this device's clock.",
  device_signed_out: 'Sign in again with `robutler agent login`.',
};

function toCliError(error: unknown): AppCliError {
  if (error instanceof AppCliError) return error;
  if (error instanceof DeviceApiError) {
    const code = clean(error.code, 80).replace(/[^A-Za-z0-9:_.-]/g, '_') || 'failed';
    return new AppCliError(code, clean(error.message) || 'The portal refused the request.', FIXES[code] ?? '');
  }
  const err = error as Error;
  if (err?.name === 'TimeoutError' || err?.name === 'AbortError' || err instanceof TypeError) {
    return new AppCliError('unreachable', 'Could not reach the portal.', 'Check the network and the portal address (`--portal`, or `webagents config get platform.url`).');
  }
  return new AppCliError('failed', clean(err?.message) || 'The command failed.');
}

function cleanDeviceName(raw: string): string {
  return clean(raw, 200).trim().slice(0, 64);
}

/** A URL the platform sent, if it is on the portal's own host; else null. Never print an address on another host. */
function onPortal(ctx: Ctx, raw: string): string | null {
  try {
    const url = new URL(raw);
    if ((url.protocol === 'https:' || url.protocol === 'http:') && url.host === ctx.client.host) return clean(url.toString(), 500);
  } catch {
    // Not a URL.
  }
  return null;
}

async function drawQr(ctx: Ctx, text: string): Promise<string | null> {
  if (ctx.deps.qr) return ctx.deps.qr(text).catch(() => null);
  return terminalQr(text);
}

/**
 * A QR code in Unicode half blocks, by the optional `qrcode-terminal`
 * package. `null` when the package is not installed or fails: the address is
 * printed either way, so the QR is only a convenience.
 */
export async function terminalQr(text: string): Promise<string | null> {
  try {
    const name = 'qrcode-terminal';
    const mod = (await import(name)) as { default?: QrModule } & QrModule;
    // The package reads its settings off `this`, so it is called as a method of the object that holds it.
    const holder: QrModule | undefined = typeof mod.default?.generate === 'function' ? mod.default : typeof mod.generate === 'function' ? mod : undefined;
    if (!holder) return null;
    return await new Promise<string | null>((resolve) => {
      try {
        holder.generate?.(text, { small: true }, (code: string) => resolve(typeof code === 'string' && code ? code : null));
      } catch {
        resolve(null);
      }
    });
  } catch {
    return null;
  }
}

interface QrModule {
  generate?: (text: string, options: { small: boolean }, callback: (code: string) => void) => void;
}

async function login(ctx: Ctx, agent: string): Promise<unknown> {
  const named = ctx.flags.get('--name');
  const deviceName = cleanDeviceName(typeof named === 'string' ? named : (ctx.deps.hostname ?? os.hostname)());
  if (!deviceName) throw usage('Give the device a name: --name "Raspberry Pi 5"');
  const deviceInfo: DeviceInfo = {
    os: clean(`${os.type()} ${os.arch()}`, 64),
    ...(ctx.deps.sdk ? { sdk: clean(ctx.deps.sdk, 64) } : {}),
  };

  // The platform's clock, so a device with none still signs inside the window.
  await ctx.client.syncClock().catch(() => false);

  const newKey = ctx.deps.newKey ?? (() => DeviceIdentity.generate());
  let key = await newKey();
  let authorization: DeviceAuthorization;
  try {
    authorization = await ctx.client.authorize(key, { agent, deviceName, deviceInfo });
  } catch (error) {
    // A key is bound once. One retry with another new key; never more.
    if (!(error instanceof DeviceApiError) || error.code !== 'key_already_bound') throw error;
    key = await newKey();
    authorization = await ctx.client.authorize(key, { agent, deviceName, deviceInfo });
  }

  const username = clean(authorization.agent.username, 80).replace(/^@/, '');
  const code = normalizeUserCode(authorization.userCode);
  const page = onPortal(ctx, authorization.verificationUri);
  if (!code || !page || !authorization.agent.id) {
    throw new AppCliError('invalid_response', `${ctx.client.host} answered with something that is not a sign-in code for this portal.`);
  }
  const sent = clean(authorization.fingerprint, 40);
  if (sent && sent !== key.fingerprint) {
    throw new AppCliError('fingerprint_mismatch', "The portal's fingerprint is not this device's key. Nothing was signed in.");
  }
  const complete = onPortal(ctx, authorization.verificationUriComplete) ?? `${page}?code=${code}`;
  const minutes = Math.max(1, Math.round(authorization.expiresIn / 60));

  ctx.say(`To sign this device in as @${username || clean(agent, 80).replace(/^@/, '')}, open this address in a browser, signed in as the agent's owner:`);
  ctx.say('');
  ctx.say(`  ${page}`);
  ctx.say('');
  ctx.say(`and enter the code:  ${code}`);
  ctx.say(`Fingerprint:         ${key.fingerprint}`);
  ctx.say('');
  ctx.say(`Allow it only if the page shows the same fingerprint. The code lasts ${minutes} minute${minutes === 1 ? '' : 's'}.`);
  if (ctx.flags.get('--no-qr') !== true && ctx.deps.isTTY && !ctx.json) {
    const qr = await drawQr(ctx, complete);
    if (qr) {
      ctx.say('');
      for (const line of qr.replace(/\n+$/, '').split('\n')) ctx.say(line);
    } else {
      ctx.say('');
      ctx.say(`Or open: ${complete}`);
    }
  }
  ctx.say('');
  ctx.say('Waiting for the owner to allow it...');

  let token;
  try {
    token = await ctx.client.pollToken(key, authorization);
  } catch (error) {
    if (error instanceof DeviceApiError && error.code === 'access_denied') {
      throw new AppCliError('access_denied', 'The sign-in was not allowed.', FIXES.access_denied);
    }
    throw error;
  }
  if (token.agent.id && token.agent.id !== authorization.agent.id) {
    throw new AppCliError('invalid_response', 'The portal answered for another agent. Nothing was stored.');
  }

  const host = ctx.client.host;
  const agentId = authorization.agent.id;
  const signIn: Omit<DeviceSignIn, 'thumbprint'> = {
    agentId,
    username: clean(token.agent.username, 80).replace(/^@/, '') || username,
    bindingId: token.bindingId,
    portal: ctx.client.origin,
    host,
    deviceName,
    signedInAt: new Date((ctx.deps.now ?? Date.now)()).toISOString(),
  };
  // One key per agent per device: the sign-in this one replaces is signed out, best effort.
  const previous = await ctx.store.load({ host, agentId }).catch(() => null);
  let backend: unknown;
  try {
    backend = await ctx.store.save(key, signIn);
  } catch (error) {
    // A key that cannot be kept must not stay signed in.
    await ctx.client.signOut(key, agentId, token.bindingId).catch(() => undefined);
    throw new AppCliError('not_stored', `The key could not be stored on this device (${clean((error as Error)?.message, 200)}), so the sign-in was undone.`);
  }
  if (previous && previous.identity.kid !== key.kid && previous.bindingId) {
    await ctx.client.signOut(previous.identity, agentId, previous.bindingId).catch(() => undefined);
  }

  ctx.say(`Signed in as @${signIn.username} on ${host}.`);
  ctx.say(backend === 'file' ? 'No OS keystore here; the key is in an owner-only file (0600).' : 'The key is in your OS keystore.');
  return { agent: { id: agentId, username: signIn.username }, bindingId: token.bindingId, fingerprint: key.fingerprint, portal: ctx.client.origin, host };
}

async function logout(ctx: Ctx, agent: string): Promise<unknown> {
  const host = ctx.client.host;
  const signIn = ctx.store.find(agent, ctx.client.origin);
  if (!signIn) {
    throw new AppCliError('not_signed_in', `This device is not signed in as ${clean(agent, 80)} on ${host}.`, 'Sign-ins on this device are listed in ~/.robutler/agents.json.');
  }
  const loaded = await ctx.store.load(signIn);
  if (!loaded) {
    await ctx.store.remove(signIn);
    throw new AppCliError(
      'key_missing',
      `No key for @${clean(signIn.username, 80)} was found on this device, so it could not sign itself out. Its entry was removed.`,
      `If the device is still listed, sign it out in the agent's settings, under Devices: ${ctx.client.origin}`,
    );
  }
  let signedOut = true;
  try {
    ({ signedOut } = await ctx.client.signOut(loaded.identity, signIn.agentId, loaded.bindingId || signIn.bindingId));
  } catch (error) {
    // A key the platform does not know as a bound device key has nothing left to end.
    if (!(error instanceof DeviceApiError) || error.status !== 401 || error.code !== 'signature_agent_invalid') throw error;
    signedOut = false;
  }
  await ctx.store.remove(signIn);
  ctx.say(
    signedOut
      ? `Signed out @${clean(signIn.username, 80)} on ${host}. The key was removed from this device.`
      : `@${clean(signIn.username, 80)} was already signed out on ${host}. The key was removed from this device.`,
  );
  return { agent: { id: signIn.agentId, username: signIn.username }, signedOut, host };
}

async function devices(ctx: Ctx, agent: string): Promise<unknown> {
  const name = agent.replace(/^@/, '');
  let body: Record<string, unknown>;
  try {
    body = await ctx.client.listDevices(name, { bearer: ctx.deps.token });
  } catch (error) {
    if (error instanceof DeviceApiError && error.status === 401) {
      throw new AppCliError(
        'browser_only',
        "The list is in the agent's settings, under Devices. It is shown to the agent's owner in the browser.",
        `Open ${ctx.client.origin} and the agent's settings.`,
      );
    }
    throw error;
  }
  const rows = Array.isArray(body.devices) ? (body.devices as Array<Record<string, unknown>>) : [];
  const listed = rows.map((row) => ({
    id: clean(row.id, 80),
    name: clean(row.name, 80),
    fingerprint: clean(row.fingerprint, 40),
    createdAt: clean(row.created_at, 40),
    lastUsedAt: clean(row.last_used_at, 40),
    lastCountry: clean(row.last_country, 8),
    signedOutAt: clean(row.signed_out_at, 40),
  }));
  const here = new Set(ctx.store.list().filter((entry) => entry.host === portalHost(ctx.client.origin)).map((entry) => entry.bindingId));
  if (listed.length === 0) ctx.say('No device is signed in as this agent.');
  for (const d of listed) {
    const state = d.signedOutAt ? `signed out ${d.signedOutAt}` : `last used ${d.lastUsedAt || 'never'}${d.lastCountry ? ` (${d.lastCountry})` : ''}`;
    ctx.say(`${d.name || '(no name)'}${here.has(d.id) ? ' (this device)' : ''}  ${d.fingerprint}  signed in ${d.createdAt || '?'}  ${state}`);
  }
  return { devices: listed };
}
