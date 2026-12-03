/**
 * The device form of the request signature, against the shared vectors in
 * `test-fixtures/agent-device/sign-in-vectors.json`. The Python SDK runs the same
 * file: a signer is correct when, given a case's key, request, `created`,
 * `expires` and nonce, it produces the signature base and the three headers
 * byte for byte (Ed25519 is deterministic).
 */
import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';

import { signDeviceMessage, signDeviceRequest, signMessage } from '../../../src/crypto/http-signature';
import { DeviceIdentity, deviceFingerprint, deviceThumbprint, normalizeUserCode } from '../../../src/crypto/device-identity';
import { AgentIdentity } from '../../../src/crypto/identity';

interface VectorCase {
  name: string;
  key: string;
  keyid: string;
  created: number;
  expires: number;
  nonce: string;
  request: { method: string; url: string; headers: Record<string, string>; body: string | null };
  covered: string[];
  signature_base: string;
  expected: { 'signature-input': string; signature: string; 'content-digest': string | null };
}

const vectors = JSON.parse(
  readFileSync(path.resolve(__dirname, '../../../../test-fixtures/agent-device/sign-in-vectors.json'), 'utf8'),
) as {
  profile: { tag: string; alg: string; label: string };
  keys: Array<{ name: string; private_seed_hex: string; private_jwk: Record<string, string>; public_jwk: { x: string }; thumbprint: string; fingerprint: string }>;
  user_codes: { alphabet: string; shown: string; accepted_as_the_same: string[]; not_codes: string[] };
  cases: VectorCase[];
};

async function keyNamed(name: string): Promise<DeviceIdentity> {
  const key = vectors.keys.find((k) => k.name === name);
  if (!key) throw new Error(`no test key ${name}`);
  return DeviceIdentity.fromPrivateJwk(key.private_jwk);
}

describe('device keys', () => {
  it.each(vectors.keys)('$name: thumbprint and fingerprint', async (key) => {
    expect(await deviceThumbprint(key.public_jwk)).toBe(key.thumbprint);
    const identity = await DeviceIdentity.fromPrivateJwk(key.private_jwk);
    expect(identity.kid).toBe(key.thumbprint);
    expect(identity.fingerprint).toBe(key.fingerprint);
    expect(deviceFingerprint(key.thumbprint)).toBe(key.fingerprint);
    expect(identity.publicJwk).toEqual({ kty: 'OKP', crv: 'Ed25519', x: key.public_jwk.x });
    // The private JWK's `d` is the seed.
    expect(Buffer.from(key.private_jwk.d, 'base64url').toString('hex')).toBe(key.private_seed_hex);
  });

  it('a new key is an Ed25519 key with a 43-character thumbprint, and no two are alike', async () => {
    const a = await DeviceIdentity.generate();
    const b = await DeviceIdentity.generate();
    expect(a.kid).toMatch(/^[A-Za-z0-9_-]{43}$/);
    expect(a.kid).not.toBe(b.kid);
    expect(a.fingerprint).toMatch(/^[BCDFGHJKLMNPQRSTVWXZ]{4}(-[BCDFGHJKLMNPQRSTVWXZ]{4}){3}$/);
    const again = await DeviceIdentity.fromPrivateJwk(a.exportPrivateJwk());
    expect(again.kid).toBe(a.kid);
  });

  it('refuses anything that is not an Ed25519 private key', async () => {
    await expect(DeviceIdentity.fromPrivateJwk(vectors.keys[0].public_jwk)).rejects.toThrow(/Ed25519 private key/);
    await expect(DeviceIdentity.fromPrivateJwk({ kty: 'EC', crv: 'P-256', x: 'a', d: 'b' })).rejects.toThrow();
    await expect(DeviceIdentity.fromPrivateJwk(null)).rejects.toThrow();
    expect(() => deviceFingerprint('short')).toThrow();
  });
});

describe('user codes', () => {
  it('accepts every spelling of the same code', () => {
    for (const spelling of vectors.user_codes.accepted_as_the_same) expect(normalizeUserCode(spelling)).toBe(vectors.user_codes.shown);
  });
  it('refuses what is not a code', () => {
    for (const not of vectors.user_codes.not_codes) expect(normalizeUserCode(not)).toBeNull();
  });
});

describe('device signature vectors', () => {
  it('carries the five cases', () => {
    expect(vectors.cases.map((c) => c.name)).toEqual([
      'authorize',
      'token poll',
      'refresh',
      'signed call, no token',
      'signed call with a token',
    ]);
  });

  it.each(vectors.cases)('$name', async (c) => {
    const key = await keyNamed(c.key);
    expect(key.kid).toBe(c.keyid);
    const signed = await signDeviceMessage(
      key,
      {
        method: c.request.method,
        url: c.request.url,
        body: c.request.body === null ? undefined : new TextEncoder().encode(c.request.body),
        headers: c.request.headers,
      },
      { created: c.created, lifetimeSeconds: c.expires - c.created, nonce: c.nonce },
    );
    expect(signed.label.base).toBe(c.signature_base);
    expect(signed.label.label).toBe(vectors.profile.label);
    expect(signed.headers['signature-input']).toBe(c.expected['signature-input']);
    expect(signed.headers.signature).toBe(c.expected.signature);
    expect(signed.headers['content-digest'] ?? null).toBe(c.expected['content-digest']);
    expect(signed.created).toBe(c.created);
    expect(signed.expires).toBe(c.expires);
    // The device form: no Signature-Agent header, and the component is not covered.
    expect(Object.keys(signed.headers)).not.toContain('signature-agent');
    expect(signed.headers['signature-input']).not.toContain('signature-agent');
    // The covered list is the case's, in order.
    const covered = signed.headers['signature-input'].slice(signed.headers['signature-input'].indexOf('(') + 1, signed.headers['signature-input'].indexOf(')'));
    expect(covered.split(' ').map((item) => item.replace(/"/g, ''))).toEqual(c.covered);
  });
});

describe('the device form', () => {
  it('covers content-digest for the two bytes {} and for any body, and not without one', async () => {
    const key = await keyNamed('device-1');
    const withBody = await signDeviceMessage(key, { method: 'POST', url: 'https://portal.test/x', body: new TextEncoder().encode('{}') });
    expect(withBody.headers['content-digest']).toBe('sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:');
    expect(withBody.headers['signature-input']).toContain('"@query" "content-digest")');
    const without = await signDeviceMessage(key, { method: 'DELETE', url: 'https://portal.test/x' });
    expect(without.headers['content-digest']).toBeUndefined();
    expect(without.headers['signature-input']).toContain('"@query")');
  });

  it('covers authorization whenever one is sent, after content-digest, whatever the header case', async () => {
    const key = await keyNamed('device-1');
    const signed = await signDeviceMessage(key, {
      method: 'POST',
      url: 'https://portal.test/x',
      body: new TextEncoder().encode('{"a":1}'),
      headers: { Authorization: '  Bearer abc  ' },
    });
    expect(signed.headers['signature-input']).toContain('("@method" "@authority" "@path" "@query" "content-digest" "authorization")');
    expect(signed.label.base).toContain('\n"authorization": Bearer abc\n');
  });

  it('signs with exactly one label, a fresh nonce each time, sixty seconds by default', async () => {
    const key = await keyNamed('device-1');
    const a = await signDeviceMessage(key, { method: 'GET', url: 'https://portal.test/api/user' });
    const b = await signDeviceMessage(key, { method: 'GET', url: 'https://portal.test/api/user' });
    expect(a.headers['signature-input'].startsWith('sig1=(')).toBe(true);
    expect(a.headers['signature-input']).not.toContain('sig2');
    expect(a.label.nonce).not.toBe(b.label.nonce);
    expect(a.expires - a.created).toBe(60);
    expect(a.headers['signature-input']).toContain(';tag="web-bot-auth"');
    await expect(signDeviceMessage(key, { method: 'GET', url: 'https://portal.test/' }, { lifetimeSeconds: 3601 })).rejects.toThrow(/lifetime/);
  });

  it('lowercases the authority and drops a default port', async () => {
    const key = await keyNamed('device-1');
    const signed = await signDeviceMessage(key, { method: 'GET', url: 'https://Portal.Test:443/api/user' });
    expect(signed.label.base).toContain('"@authority": portal.test\n');
  });

  it('signDeviceRequest sets the headers on the request and removes a Signature-Agent', async () => {
    const key = await keyNamed('device-2');
    const request = new Request('https://portal.test/api/agents/device/refresh', {
      method: 'POST',
      headers: { 'content-type': 'application/json', 'signature-agent': 'sig1="https://x.example/.well-known/jwks.json"' },
      body: '{}',
      redirect: 'error',
    });
    const signed = await signDeviceRequest(key, request);
    expect(signed.headers.get('signature-agent')).toBeNull();
    expect(signed.headers.get('signature-input')).toContain(`keyid="${key.kid}"`);
    expect(signed.headers.get('content-digest')).toBe('sha-256=:RBNvo1WzZ4oRRq0W9+hknpT7T8If536DEMBg9hyq/4o=:');
    expect(signed.redirect).toBe('error');
    expect(await signed.text()).toBe('{}');
  });

  it('leaves the published-key form as it was: Signature-Agent sent and covered', async () => {
    const identity = new AgentIdentity({ agentId: 'mini', issuer: 'https://agent.example/agents/mini' });
    await identity.initialize();
    const signed = await signMessage(identity, { method: 'GET', url: 'https://portal.test/api/user' });
    expect(signed.headers['signature-agent']).toContain('https://agent.example/agents/mini/.well-known/jwks.json');
    expect(signed.headers['signature-input']).toContain('"signature-agent";key="sig1")');
  });
});
