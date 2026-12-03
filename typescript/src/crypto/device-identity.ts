/**
 * A device identity: the one Ed25519 key a device holds after
 * `robutler agent login`.
 *
 * An agent that runs on a device (a single-board computer, a gateway, a
 * laptop) has no public URL to publish a key set at, so it cannot use
 * `AgentIdentity`, whose `issuer` is the URL the platform fetches keys from.
 * A device identity has no URL at all. Its key is made on the device, the
 * agent's owner approves it once in a browser, and from then on the platform
 * knows the key by its RFC 7638 thumbprint, which is the `keyid` of every
 * signature (`signDeviceMessage` in `http-signature.ts`).
 *
 * A KEY IS BOUND ONCE. After a sign-out, or to sign in as another agent, the
 * device makes a new key; the platform refuses a key it has seen before.
 *
 * The private key leaves this object only through `exportPrivateJwk()`, which
 * exists so the caller can put it in the secret store.
 */

import { calculateJwkThumbprint } from 'jose';
import type { HeldKey } from './identity';

/** The letters of a user code and of a fingerprint: no vowels, no digits, nothing that reads as another letter. */
export const DEVICE_CODE_ALPHABET = 'BCDFGHJKLMNPQRSTVWXZ';

/** An Ed25519 public key as the platform takes it: exactly these three members. */
export interface DevicePublicJwk {
  kty: 'OKP';
  crv: 'Ed25519';
  x: string;
}

/** The private half, as it is kept in the secret store. */
export interface DevicePrivateJwk extends DevicePublicJwk {
  d: string;
}

const B64URL_32_BYTES = /^[A-Za-z0-9_-]{43}$/;

function base64UrlToBytes(value: string): Uint8Array {
  const padded = value.replace(/-/g, '+').replace(/_/g, '/') + '='.repeat((4 - (value.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/**
 * The fingerprint a person compares: the first 16 bytes of the thumbprint,
 * each mapped to `DEVICE_CODE_ALPHABET[byte % 20]`, in groups of four:
 * `XXXX-XXXX-XXXX-XXXX`. The approval page shows the same string.
 */
export function deviceFingerprint(thumbprint: string): string {
  if (!B64URL_32_BYTES.test(thumbprint)) throw new Error('not an RFC 7638 SHA-256 thumbprint');
  const bytes = base64UrlToBytes(thumbprint);
  let letters = '';
  for (let i = 0; i < 16; i += 1) letters += DEVICE_CODE_ALPHABET[bytes[i] % DEVICE_CODE_ALPHABET.length];
  return (letters.match(/.{4}/g) as string[]).join('-');
}

/**
 * A user code as the platform compares it: without case, dashes or spaces.
 * Returns the eight letters as `XXXX-XXXX`, or `null` when the input is not
 * a code (wrong length, or a character outside the alphabet).
 */
export function normalizeUserCode(input: string): string | null {
  if (typeof input !== 'string') return null;
  const letters = input.replace(/[\s-]/g, '').toUpperCase();
  if (letters.length !== 8) return null;
  for (const letter of letters) if (!DEVICE_CODE_ALPHABET.includes(letter)) return null;
  return `${letters.slice(0, 4)}-${letters.slice(4)}`;
}

/** The RFC 7638 SHA-256 thumbprint of an Ed25519 public JWK: base64url, no padding, 43 characters. */
export async function deviceThumbprint(jwk: { x: string }): Promise<string> {
  return calculateJwkThumbprint({ kty: 'OKP', crv: 'Ed25519', x: jwk.x }, 'sha256');
}

export class DeviceIdentity implements HeldKey {
  private constructor(
    /** The RFC 7638 thumbprint: the `keyid` on the wire. */
    readonly kid: string,
    readonly publicJwk: DevicePublicJwk,
    private readonly privateJwk: DevicePrivateJwk,
    private readonly signingKey: CryptoKey,
  ) {}

  /** A new key. Every sign-in starts with one. */
  static async generate(): Promise<DeviceIdentity> {
    const pair = (await crypto.subtle.generateKey({ name: 'Ed25519' }, true, ['sign', 'verify'])) as CryptoKeyPair;
    const jwk = (await crypto.subtle.exportKey('jwk', pair.privateKey)) as JsonWebKey;
    return DeviceIdentity.fromPrivateJwk(jwk as unknown as DevicePrivateJwk);
  }

  /** The identity a stored private JWK holds. Anything but an Ed25519 private key is refused. */
  static async fromPrivateJwk(jwk: unknown): Promise<DeviceIdentity> {
    const candidate = (jwk ?? {}) as Partial<DevicePrivateJwk>;
    if (
      candidate.kty !== 'OKP' ||
      candidate.crv !== 'Ed25519' ||
      typeof candidate.x !== 'string' ||
      typeof candidate.d !== 'string' ||
      !B64URL_32_BYTES.test(candidate.x) ||
      !B64URL_32_BYTES.test(candidate.d)
    ) {
      throw new Error('not an Ed25519 private key');
    }
    const privateJwk: DevicePrivateJwk = { kty: 'OKP', crv: 'Ed25519', x: candidate.x, d: candidate.d };
    const signingKey = await crypto.subtle.importKey('jwk', privateJwk as JsonWebKey, { name: 'Ed25519' }, false, ['sign']);
    const publicJwk: DevicePublicJwk = { kty: 'OKP', crv: 'Ed25519', x: privateJwk.x };
    return new DeviceIdentity(await deviceThumbprint(publicJwk), publicJwk, privateJwk, signingKey);
  }

  /** What a person compares with the approval page. */
  get fingerprint(): string {
    return deviceFingerprint(this.kid);
  }

  /** Ed25519 over `data`: the 64 signature bytes. */
  async sign(data: Uint8Array): Promise<Uint8Array> {
    return new Uint8Array(await crypto.subtle.sign('Ed25519', this.signingKey, data as unknown as ArrayBuffer));
  }

  /** The private key, for the secret store and nowhere else. */
  exportPrivateJwk(): DevicePrivateJwk {
    return { ...this.privateJwk };
  }
}
