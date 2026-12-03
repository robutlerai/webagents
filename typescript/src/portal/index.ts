/**
 * Portal transport internals.
 *
 * The `connect()` / `host()` entry points that used to live here are GONE.
 * They were wrappers: everything they added belongs to the normal path and
 * now lives there — the agent card at the origin with `metadata.publicKey`,
 * the persisted signing key and the presence heartbeat are `serve()`'s
 * (src/server/node.ts), and starting the reverse bridge is
 * `PortalConnectSkill`'s (src/skills/transport/portal-connect).
 *
 * What remains is the transport itself plus the credential guard worth
 * keeping.
 */
export {
  runPortalBridge,
  checkAgentToken,
  checkPortalCredential,
  signPortalUpgrade,
  signPortalUpgradeAsDevice,
  findDeviceCredential,
  resolvePortalWsUrl,
  sanitizeMessages,
  PortalCredentialError,
  PORTAL_TURN_METADATA_KEY,
  portalTurnOf,
  type PortalTurn,
  type PortalBridgeOptions,
  type PortalCredential,
  type DeviceCredential,
  type TerminalRouterLike,
} from './connect';

// Agent sign-in by device authorization (`robutler agent login`): the client
// and the store a signed-in device keeps its key in.
export {
  DeviceClient,
  DeviceApiError,
  DeviceTokenSource,
  DEVICE_GRANT_TYPE,
  type DeviceAuthorization,
  type DeviceToken,
  type DeviceInfo,
  type DeviceClientOptions,
  type SignedFetchInit,
} from './device-login';
export {
  DeviceStore,
  loadDeviceSignIn,
  deviceKeyName,
  storedKeyName,
  portalHost,
  type DeviceSignIn,
  type DeviceStoreOptions,
} from './device-store';
